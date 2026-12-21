"""Thin, dependency-free wrappers around the ffmpeg / ffprobe binaries."""
from __future__ import annotations

import functools
import json
import logging
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .errors import FFmpegError

log = logging.getLogger(__name__)
REQUIRED_FILTERS = ("sidechaincompress", "loudnorm", "alimiter", "acrossfade", "amix", "adelay", "apad")
MIN_VERSION = (4, 4)
INSTALL_HINT = "install ffmpeg >= 4.4 (apt install ffmpeg | brew install ffmpeg | https://ffmpeg.org/download.html)"


def binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise FFmpegError(f"{name} not found on PATH; {INSTALL_HINT}")
    return path


def base_cmd(loglevel: str = "error") -> list[str]:
    return [binary("ffmpeg"), "-hide_banner", "-nostdin", "-nostats", "-y", "-loglevel", loglevel]


def run(cmd: list[str], *, text: bool = True) -> subprocess.CompletedProcess[str]:
    log.debug("run: %s", " ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=text, check=False)
    except OSError as e:
        raise FFmpegError(f"cannot execute {cmd[0]}: {e}; {INSTALL_HINT}", cmd) from e
    if proc.returncode != 0:
        raise FFmpegError(f"{Path(cmd[0]).name} exited with code {proc.returncode}", cmd, proc.stderr)
    return proc


@functools.lru_cache(maxsize=1)
def version() -> tuple[int, ...] | None:
    out = run([binary("ffmpeg"), "-hide_banner", "-version"]).stdout.splitlines()[0]
    m = re.search(r"version\s+n?(\d+)\.(\d+)(?:\.(\d+))?", out)
    return tuple(int(x) for x in m.groups() if x is not None) if m else None


@functools.lru_cache(maxsize=1)
def filters() -> frozenset[str]:
    out = run([binary("ffmpeg"), "-hide_banner", "-filters"]).stdout
    return frozenset(m.group(1) for m in re.finditer(r"^\s*[A-Z.|]{2,3}\s+(\S+)\s+\S*->", out, re.M))


@functools.lru_cache(maxsize=1)
def amix_has_normalize() -> bool:
    return "normalize" in run([binary("ffmpeg"), "-hide_banner", "-h", "filter=amix"]).stdout


def check_capabilities() -> None:
    binary("ffprobe")
    v = version()
    if v is not None and v[:2] < MIN_VERSION:
        raise FFmpegError(f"ffmpeg {'.'.join(map(str, v))} is too old (need >= 4.4); {INSTALL_HINT}")
    have = filters()
    missing = [f for f in REQUIRED_FILTERS if f not in have]
    if missing:
        raise FFmpegError(f"ffmpeg build lacks required filters: {', '.join(missing)}; {INSTALL_HINT}")
    if not amix_has_normalize():
        raise FFmpegError(f"ffmpeg amix has no 'normalize' option (needs >= 4.4); {INSTALL_HINT}")


@dataclass(frozen=True)
class Probe:
    duration: float
    sample_rate: int
    channels: int


def probe(path: Path) -> Probe:
    out = run([binary("ffprobe"), "-v", "error", "-show_entries", "format=duration:stream=sample_rate,channels",
               "-select_streams", "a:0", "-of", "json", str(path)]).stdout
    data = json.loads(out or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise FFmpegError(f"{path} has no audio stream")
    dur_s = (data.get("format") or {}).get("duration")
    try:
        dur = float(dur_s or "")
    except (TypeError, ValueError):
        dur = _decode_duration(path)
    return Probe(max(dur, 0.0), int(streams[0].get("sample_rate", 48000)), int(streams[0].get("channels", 2)))


def _decode_duration(path: Path) -> float:
    err = run([binary("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(path), "-f", "null", "-"]).stderr
    times = re.findall(r"time=(\d+):(\d+):([\d.]+)", err)
    if not times:
        return 0.0
    h, m, s = times[-1]
    return int(h) * 3600 + int(m) * 60 + float(s)


@dataclass(frozen=True)
class Loudness:
    i: float
    tp: float
    lra: float
    thresh: float
    offset: float

    @property
    def silent(self) -> bool:
        return self.i <= -69.0


def _num(v: object, default: float = -70.0) -> float:
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def measure(path: Path, af: str = "") -> Loudness:
    """loudnorm pass 1: integrated loudness, true peak, LRA (silence reads as -70)."""
    chain = (af + "," if af else "") + "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json"
    cmd = [*base_cmd("info"), "-i", str(path), "-af", chain, "-f", "null", "-"]
    err = run(cmd).stderr
    blocks = re.findall(r"\{[^{}]*\}", err, re.S)
    if not blocks:
        raise FFmpegError("loudnorm produced no measurement", cmd, err)
    d = json.loads(blocks[-1])
    return Loudness(_num(d.get("input_i")), _num(d.get("input_tp")), _num(d.get("input_lra"), 0.0),
                    _num(d.get("input_thresh")), _num(d.get("target_offset"), 0.0))

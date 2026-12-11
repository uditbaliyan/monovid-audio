"""`mvaudio doctor`: environment and library health checks."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from . import ff
from .errors import FFmpegError, MonovidAudioError
from .library import LICENSES, Library, sha256_file


@dataclass
class Check:
    status: str   # PASS | WARN | FAIL
    name: str
    detail: str = ""


def run_doctor(library: Path | None = None) -> list[Check]:
    out: list[Check] = []
    try:
        ffmpeg, ffprobe = ff.binary("ffmpeg"), ff.binary("ffprobe")
        v = ff.version()
        if v is None:
            out.append(Check("WARN", "ffmpeg version", "could not parse version string (git build?)"))
        elif v[:2] < ff.MIN_VERSION:
            out.append(Check("FAIL", "ffmpeg version", f"{'.'.join(map(str, v))} < 4.4; {ff.INSTALL_HINT}"))
        else:
            out.append(Check("PASS", "ffmpeg version", f"{'.'.join(map(str, v))} ({ffmpeg})"))
        out.append(Check("PASS", "ffprobe", ffprobe))
        have = ff.filters()
        for f in ff.REQUIRED_FILTERS:
            out.append(Check("PASS" if f in have else "FAIL", f"filter {f}", "" if f in have else ff.INSTALL_HINT))
        out.append(Check("PASS" if ff.amix_has_normalize() else "FAIL", "amix normalize option"))
    except FFmpegError as e:
        out.append(Check("FAIL", "ffmpeg/ffprobe", str(e).splitlines()[0]))
        return out
    lib = Library(library)
    root = lib.root
    try:
        root.mkdir(parents=True, exist_ok=True)
        ok = os.access(root, os.W_OK)
        out.append(Check("PASS" if ok else "FAIL", "library writable", str(root)))
    except OSError as e:
        out.append(Check("FAIL", "library writable", f"{root}: {e}"))
        return out
    try:
        raw = lib.raw_index()
    except MonovidAudioError as e:
        out.append(Check("FAIL", "index valid", str(e)))
        return out
    out.append(Check("PASS", "index valid", f"{len(raw)} entries ({lib.index_path})"))
    for d in raw:
        f = str(d.get("file", "?"))
        lic = str(d.get("license") or "").lower()
        if not lic:
            out.append(Check("FAIL", f"license {f}", "missing license"))
        elif lic not in LICENSES:
            out.append(Check("FAIL", f"license {f}", f"unsupported license {lic!r}"))
        if not d.get("source_url"):
            out.append(Check("WARN", f"source {f}", "no source_url recorded"))
        p = root / f
        if not p.is_file():
            out.append(Check("FAIL", f"file {f}", "listed in index but missing on disk"))
        elif d.get("sha256") and sha256_file(p) != d["sha256"]:
            out.append(Check("WARN", f"hash {f}", "sha256 differs from index (file modified since added)"))
    if not any(c.status != "PASS" and c.name.split()[0] in ("license", "file", "hash", "source") for c in out):
        out.append(Check("PASS", "index entries", "licenses present, files present, hashes match"))
    return out


def format_checks(checks: list[Check]) -> str:
    return "\n".join(f"{c.status:4} {c.name}" + (f": {c.detail}" if c.detail else "") for c in checks)

"""Small PCM analysis helpers (stdlib only; uses numpy when it happens to be installed)."""
from __future__ import annotations

import math
import subprocess
import sys
from array import array
from collections.abc import Sequence
from pathlib import Path

from . import ff

Samples = Sequence[float]


def read_pcm(path: Path, sr: int = 16000, af: str = "", channels: int = 1) -> array[float]:
    """Decode to float32 mono (or `channels`) at `sr` through ffmpeg."""
    cmd = [ff.binary("ffmpeg"), "-v", "error", "-nostdin", "-i", str(path)]
    if af:
        cmd += ["-af", af]
    cmd += ["-f", "f32le", "-ac", str(channels), "-ar", str(sr), "-"]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        from .errors import FFmpegError
        raise FFmpegError("decode failed", cmd, proc.stderr.decode(errors="replace"))
    a: array[float] = array("f")
    a.frombytes(proc.stdout[: len(proc.stdout) // 4 * 4])
    if sys.byteorder == "big":
        a.byteswap()
    return a


def _sumsq(seg: Samples) -> float:
    try:
        import numpy as np
        arr = np.asarray(seg, dtype="float64")
        return float(np.dot(arr, arr))
    except ImportError:
        return math.fsum(x * x for x in seg)


def rms_db(x: Samples, start: float = 0.0, end: float | None = None, sr: int = 16000) -> float:
    a = int(start * sr)
    b = len(x) if end is None else min(len(x), int(end * sr))
    seg = x[a:b]
    if not len(seg):
        return -120.0
    p = _sumsq(seg) / len(seg)
    return 10 * math.log10(p) if p > 1e-12 else -120.0


def max_step(x: Samples, start: float, end: float, sr: int = 16000) -> float:
    """Largest |x[n]-x[n-1]| inside [start, end] seconds."""
    a, b = max(1, int(start * sr)), min(len(x), int(end * sr))
    return max((abs(x[i] - x[i - 1]) for i in range(a, b)), default=0.0)


def onset_time(x: Samples, sr: int, after: float = 0.0, rel: float = 0.1) -> float | None:
    """First time after `after` where |x| exceeds rel * global peak."""
    peak = max((abs(v) for v in x), default=0.0)
    if peak <= 0:
        return None
    thr = rel * peak
    for i in range(int(after * sr), len(x)):
        if abs(x[i]) > thr:
            return i / sr
    return None


def voiced_windows(words: Sequence[dict[str, float]], gap: float = 0.25, lead: float = 0.15,
                   trail: float = 0.05, min_len: float = 0.25) -> list[tuple[float, float]]:
    """Merge word timings into speech windows, trimmed so ducking attack has settled."""
    spans: list[list[float]] = []
    for w in words:
        s, e = float(w["start"]), float(w["end"])
        if spans and s - spans[-1][1] <= gap:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
    out = [(s + lead, e - trail) for s, e in spans]
    return [(s, e) for s, e in out if e - s >= min_len]


def detect_voiced(x: Samples, sr: int = 16000, frame: float = 0.05, drop_db: float = 25.0) -> list[tuple[float, float]]:
    """Energy-based fallback when no word timings exist."""
    n = int(frame * sr)
    if n <= 0 or len(x) < n:
        return []
    levels = [rms_db(x[i:i + n], sr=sr) for i in range(0, len(x) - n + 1, n)]
    thr = max(levels) - drop_db
    words = [{"start": i * frame, "end": (i + 1) * frame} for i, lv in enumerate(levels) if lv > thr]
    return voiced_windows(words, gap=frame * 5)

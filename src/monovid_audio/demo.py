"""Synthesize CC0 demo assets with ffmpeg so the tool works with zero downloads."""
from __future__ import annotations

import tempfile
from pathlib import Path

from . import ff
from .library import Library

SOURCE = "generated:monovid_audio.demo"
AUTHOR = "monovid-audio (synthesized in code)"


def _stereo_noise(seed: int, dur: float, color: str, amp: float, post: str) -> list[str]:
    g = (f"anoisesrc=d={dur}:c={color}:r=48000:a={amp}:seed={seed}[l];"
         f"anoisesrc=d={dur}:c={color}:r=48000:a={amp}:seed={seed + 1}[r];"
         f"[l][r]join=inputs=2:channel_layout=stereo,{post}")
    return ["-filter_complex", g]


def _specs() -> list[tuple[str, str, bool, list[str]]]:
    hit = "0.9*sin(2*PI*55*t)*exp(-5*t)+0.35*sin(2*PI*110*t)*exp(-9*t)+0.2*sin(2*PI*220*t)*exp(-14*t)"
    creak = ("0.35*sin(2*PI*(140*t+55*t*t)+2*sin(2*PI*23*t))*(0.55+0.45*sin(2*PI*9*t))"
             "*min(1,t*20)*min(1,(1.4-t)*10)")
    return [
        ("beds/brown_noise.wav", "bed", False,
         _stereo_noise(11, 24, "brown", 0.5, "lowpass=f=4000,aformat=sample_fmts=s16")),
        ("beds/rain_loop.wav", "bed", False,
         _stereo_noise(7, 24, "white", 0.4, "highpass=f=1200,lowpass=f=10000,tremolo=f=0.35:d=0.25,"
                                           "aformat=sample_fmts=s16")),
        ("stingers/low_hit.wav", "stinger", False,
         ["-f", "lavfi", "-i", f"aevalsrc='{hit}':d=1.5:s=48000", "-ac", "2"]),
        ("stingers/door_creak.wav", "stinger", False,
         ["-f", "lavfi", "-i", f"aevalsrc='{creak}':d=1.4:s=48000", "-ac", "2"]),
    ]


def generate_demo_assets(library: Path | str | None = None) -> list[str]:
    """Create the four demo assets in the library (skips ones already indexed). Returns files added."""
    lib = Library(library)
    have = {a.file for a in lib.assets()}
    added: list[str] = []
    with tempfile.TemporaryDirectory(prefix="mvaudio-demo-") as td:
        for rel, kind, loopable, args in _specs():
            if rel in have and (lib.root / rel).is_file():
                continue
            tmp = Path(td) / Path(rel).name
            ff.run([*ff.base_cmd(), *args, "-c:a", "pcm_s16le", "-ar", "48000", str(tmp)])
            entry = lib.add(tmp, kind, "cc0", SOURCE, AUTHOR, loopable)
            added.append(entry.file)
    return added

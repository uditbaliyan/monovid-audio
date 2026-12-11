from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from monovid_audio import ff
from monovid_audio.demo import generate_demo_assets
from monovid_audio.library import Library

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    skip = pytest.mark.skip(reason="ffmpeg/ffprobe not found on PATH; install ffmpeg >= 4.4 to run these tests")
    for it in items:
        if "ffmpeg" in it.keywords and not HAVE_FFMPEG:
            it.add_marker(skip)


def gen(args: list[str]) -> None:
    ff.run([*ff.base_cmd(), *args])


def make_voice(path: Path, bursts: list[tuple[float, float]], dur: float, sr: int = 48000, ch: int = 1,
               freq: float = 220.0, amp: float = 0.2) -> Path:
    """Sine 'speech' bursts at known timings; silence elsewhere."""
    gate = "+".join(f"between(t,{a},{b})" for a, b in bursts) or "0"
    gen(["-f", "lavfi", "-i", f"aevalsrc='{amp}*sin(2*PI*{freq}*t)*({gate})':d={dur}:s={sr}", "-ac", str(ch), str(path)])
    return path


def make_silence(path: Path, dur: float, sr: int = 48000, ch: int = 1) -> Path:
    layout = "mono" if ch == 1 else "stereo"
    gen(["-f", "lavfi", "-i", f"anullsrc=r={sr}:cl={layout}", "-t", str(dur), str(path)])
    return path


def make_sine(path: Path, freq: float, dur: float, amp: float = 0.3) -> Path:
    gen(["-f", "lavfi", "-i", f"sine=f={freq}:d={dur}:r=48000", "-af", f"volume={amp}", "-ac", "2", str(path)])
    return path


def make_noise(path: Path, dur: float, color: str = "white", amp: float = 0.3, seed: int = 3) -> Path:
    gen(["-f", "lavfi", "-i", f"anoisesrc=d={dur}:c={color}:r=48000:a={amp}:seed={seed}", "-ac", "2", str(path)])
    return path


def make_click(path: Path) -> Path:
    gen(["-f", "lavfi", "-i", "aevalsrc='0.8*sin(2*PI*1000*t)*lt(t,0.01)':d=0.3:s=48000", "-ac", "2", str(path)])
    return path


def words_for(bursts: list[tuple[float, float]], cues: list[dict] | None = None, dur: float = 0.0) -> dict:
    ws = [{"index": i, "text": f"w{i}", "start": a, "end": b, "speaker": "", "paragraph": 0, "sentence": 0}
          for i, (a, b) in enumerate(bursts)]
    return {"duration": dur, "words": ws, "meta": {"cues": cues or []}}


@pytest.fixture(scope="session")
def demo_lib(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("demo_lib")
    generate_demo_assets(root)
    return root


@pytest.fixture()
def lib(tmp_path: Path) -> Library:
    return Library(tmp_path / "lib")


def add(lib: Library, src: Path, kind: str, loopable: bool = False) -> str:
    return lib.add(src, kind, "cc0", "test:synth", "tests", loopable).file

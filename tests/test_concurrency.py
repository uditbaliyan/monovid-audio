from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import make_sine
from monovid_audio import Library, mix

pytestmark = pytest.mark.ffmpeg


def test_parallel_adds_keep_every_entry(tmp_path):
    files = [make_sine(tmp_path / f"a{i}.wav", 200 + 50 * i, 1) for i in range(8)]
    root = tmp_path / "lib"
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda f: Library(root).add(f, "foley", "cc0", "test:synth"), files))
    assert len(Library(root).assets()) == 8


def test_add_restores_a_deleted_file(tmp_path):
    src = make_sine(tmp_path / "a.wav", 300, 1)
    lib = Library(tmp_path / "lib")
    entry = lib.add(src, "bed", "cc0", "test:synth")
    (lib.root / entry.file).unlink()
    lib.add(src, "bed", "cc0", "test:synth")
    assert (lib.root / entry.file).is_file() and len(lib.assets()) == 1


def test_parallel_mixes_to_one_output(tmp_path):
    voice = make_sine(tmp_path / "v.wav", 300, 3)
    out = tmp_path / "o.wav"
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: mix(voice, recipe="none", out=out), range(4)))
    assert out.is_file() and not list(tmp_path.glob(".*.part*"))


def test_shared_work_dir_does_not_swap_audio(tmp_path):
    voices = [make_sine(tmp_path / f"v{d}.wav", 300, d) for d in (3, 12)]

    def run(v):
        return mix(v, recipe="none", out=v.with_suffix(".out.wav"), work_dir=tmp_path / "wd")

    with ThreadPoolExecutor(2) as pool:
        short, long = pool.map(run, voices)
    assert abs(short.duration_s - 3) < 0.05 and abs(long.duration_s - 12) < 0.05

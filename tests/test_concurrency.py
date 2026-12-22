from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import make_sine
from monovid_audio import Library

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

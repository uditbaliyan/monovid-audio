from __future__ import annotations

import pytest

from conftest import add, make_silence, make_sine, make_voice
from monovid_audio import Library, RecipeError, mix
from monovid_audio import analysis as A
from monovid_audio.recipe import load_recipe

pytestmark = pytest.mark.ffmpeg


def test_layer_validation():
    r = load_recipe({"layers": [{"file": "beds/wind.wav", "gain_db": -9, "start_s": 4, "fade_s": 2}]})
    assert r.layers[0].gain_db == -9 and r.layers[0].start_s == 4 and r.layers[0].end_s is None
    for bad in ([{}], [{"file": "a", "gain": 1}], [{"file": "a", "start_s": 5, "end_s": 3}], {"file": "a"}):
        with pytest.raises(RecipeError):
            load_recipe({"layers": bad})


def _setup(lib: Library, tmp_path):
    add(lib, make_sine(tmp_path / "base.wav", 300, 3.0, amp=0.3), "bed", loopable=True)
    add(lib, make_sine(tmp_path / "wind.wav", 700, 3.0, amp=0.3), "bed", loopable=True)


def test_layer_enters_and_leaves_gradually_relative_to_bed(lib: Library, tmp_path):
    _setup(lib, tmp_path)
    v = make_silence(tmp_path / "v.wav", 30)
    rec = {"bed": "beds/base.wav", "fade_in_s": 0, "fade_out_s": 0, "duck": None, "bed_gain_db": -10,
           "layers": [{"file": "beds/wind.wav", "gain_db": -6, "start_s": 8, "end_s": 22, "fade_s": 4}]}
    r = mix(v, None, rec, out=tmp_path / "o.wav", library=lib.root, work_dir=tmp_path / "wd")
    band = lambda f, w: ",".join([f"bandpass=f={f}:width_type=h:w={w}"] * 2)                # noqa: E731
    hi = A.read_pcm(r.premix, 48000, af=band(700, 120))                         # the 700 Hz layer only
    lo = A.read_pcm(r.premix, 48000, af=band(300, 80))                          # the 300 Hz bed only
    a, b, c = (A.rms_db(hi, x, x + 0.3, 48000) for x in (8.2, 10.0, 14.0))
    assert A.rms_db(hi, 2.0, 6.0, 48000) < c - 20                                 # absent before start_s (bed leaks a little)
    assert a < b < c                                                              # swells in, no sudden onset
    assert abs((c - A.rms_db(lo, 14.0, 14.3, 48000)) + 6.0) < 1.0               # layer sits 6 dB under the bed
    assert A.rms_db(hi, 26.0, 29.0, 48000) < c - 20                                 # gone after end_s
    assert A.rms_db(hi, 21.6, 21.9, 48000) < c - 6                                # and it fades out before end_s


def test_layers_duck_with_the_bed_and_are_attributed(lib: Library, tmp_path):
    _setup(lib, tmp_path)
    v = make_voice(tmp_path / "v.wav", [(1.0, 9.0)], 10, amp=0.3)
    rec = {"bed": "beds/base.wav", "duck": {"threshold": 0.01, "ratio": 20}, "layers": [{"file": "beds/wind.wav"}]}
    r = mix(v, None, rec, out=tmp_path / "o.wav", library=lib.root, work_dir=tmp_path / "wd")
    assert r.bed_reduction_db is not None and r.bed_reduction_db > 8
    assert any(a["role"] == "layer" for a in r.attribution)


def test_layers_without_bed_warn(lib: Library, tmp_path):
    _setup(lib, tmp_path)
    v = make_silence(tmp_path / "v.wav", 4)
    r = mix(v, None, {"layers": [{"file": "beds/wind.wav"}], "duck": None}, out=tmp_path / "o.wav", library=lib.root)
    assert any("layers" in w and "no bed" in w for w in r.warnings)

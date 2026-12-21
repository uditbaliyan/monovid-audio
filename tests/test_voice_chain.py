from __future__ import annotations

import pytest

from conftest import add, make_sine, make_voice
from monovid_audio import Library, RecipeError, mix
from monovid_audio import analysis as A
from monovid_audio.recipe import load_recipe

pytestmark = pytest.mark.ffmpeg


def test_voice_recipe_validation():
    assert load_recipe({}).voice is None
    assert load_recipe({"voice": "horror"}).voice.reverb_s == 1.6
    assert load_recipe({"voice": {"preset": "clean", "warmth_db": 4}}).voice.warmth_db == 4
    with pytest.raises(RecipeError):
        load_recipe({"voice": "nope"})
    with pytest.raises(RecipeError):
        load_recipe({"voice": {"warmht_db": 1}})
    with pytest.raises(RecipeError):
        load_recipe({"voice": {"reverb_s": 99}})


def test_voice_chain_renders_and_adds_reverb_tail(lib: Library, tmp_path):
    add(lib, make_sine(tmp_path / "b.wav", 200, 3.0), "bed", loopable=True)
    v = make_voice(tmp_path / "v.wav", [(0.5, 1.5)], 4, amp=0.3)
    base = {"bed": "beds/b.wav", "bed_gain_db": -40, "duck": None, "loudness": {"target_lufs": -20}}
    dry = mix(v, None, base, out=tmp_path / "dry.wav", library=lib.root, work_dir=tmp_path / "wd")
    wet = mix(v, None, {**base, "voice": {"reverb_db": -6, "reverb_s": 1.5}}, out=tmp_path / "wet.wav",
              library=lib.root, work_dir=tmp_path / "ww")
    assert abs(wet.duration_s - dry.duration_s) < 0.05
    # energy right after the burst ends (voice is silent from 1.5 s) must be higher with the reverb tail
    a = A.read_pcm(dry.premix, 48000, af="highpass=f=100")
    b = A.read_pcm(wet.premix, 48000, af="highpass=f=100")
    assert A.rms_db(b, 1.6, 2.0, 48000) > A.rms_db(a, 1.6, 2.0, 48000) + 6


def test_voice_chain_still_ducks_bed(lib: Library, tmp_path):
    add(lib, make_sine(tmp_path / "b.wav", 300, 3.0), "bed", loopable=True)
    v = make_voice(tmp_path / "v.wav", [(0.5, 5.5)], 6, amp=0.3)
    r = mix(v, None, {"bed": "beds/b.wav", "voice": "horror", "duck": {"threshold": 0.01, "ratio": 20}},
            out=tmp_path / "o.wav", library=lib.root)
    assert r.bed_reduction_db is not None and r.bed_reduction_db >= 8
    assert r.voice_delta_db is None

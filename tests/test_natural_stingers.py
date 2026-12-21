from __future__ import annotations

import pytest

from conftest import add, make_noise, make_silence, make_sine
from monovid_audio import Cue, Library, RecipeError, mix
from monovid_audio import analysis as A
from monovid_audio.recipe import load_recipe

pytestmark = pytest.mark.ffmpeg


def test_recipe_validation_and_effective_options():
    r = load_recipe({"stinger_fade_in_s": 0.4, "stinger_overrides": {"hit": {"fade_in_s": 0.1, "pan": -0.5}}})
    assert r.sting_opts("riser")["fade_in_s"] == 0.4
    assert r.sting_opts("hit") == {"fade_in_s": 0.1, "fade_out_s": 0.0, "lead_s": 0.0, "gain_db": 0.0, "pan": -0.5}
    for bad in ({"stinger_overrides": {"hit": {"fade": 1}}}, {"stinger_overrides": {"hit": {"pan": 2}}},
                {"stinger_overrides": [1]}, {"stinger_fade_in_s": -1}, {"bed_crossfade_s": 0}):
        with pytest.raises(RecipeError):
            load_recipe(bad)


def test_stinger_fades_and_lead(lib: Library, tmp_path):
    add(lib, make_noise(tmp_path / "w.wav", 3.0, amp=0.5), "stinger")
    v = make_silence(tmp_path / "v.wav", 9)
    rec = {"stingers": {"w": "stingers/w.wav"}, "duck": None, "stinger_fade_in_s": 0.6, "stinger_fade_out_s": 1.0,
           "stinger_lead_s": 0.5}
    r = mix(v, None, rec, cues=[Cue("sfx", "w", time=4.0)], out=tmp_path / "o.wav", library=lib.root, work_dir=tmp_path / "wd")
    assert r.stingers[0]["placed_s"] == pytest.approx(3.5)                         # starts early; requested time unchanged
    x = A.read_pcm(r.premix, 48000)
    assert A.rms_db(x, 3.5, 3.56, 48000) < A.rms_db(x, 4.4, 4.9, 48000) - 12      # eased in, no click-on
    assert A.rms_db(x, 6.44, 6.5, 48000) < A.rms_db(x, 5.0, 5.5, 48000) - 12      # eased out, no click-off


def test_per_stinger_override_and_pan(lib: Library, tmp_path):
    add(lib, make_noise(tmp_path / "w.wav", 2.0, amp=0.5), "stinger")
    v = make_silence(tmp_path / "v.wav", 5)
    rec = {"stingers": {"w": "stingers/w.wav"}, "duck": None, "stinger_fade_in_s": 0.5,
           "stinger_overrides": {"w": {"fade_in_s": 0.0, "pan": -1.0, "gain_db": -3}}}
    r = mix(v, None, rec, cues=[Cue("sfx", "w", time=1.0)], out=tmp_path / "o.wav", library=lib.root, work_dir=tmp_path / "wd")
    left = A.read_pcm(r.premix, 48000, af="pan=mono|c0=c0")
    right = A.read_pcm(r.premix, 48000, af="pan=mono|c0=c1")
    assert A.rms_db(left, 1.2, 1.6, 48000) > -30
    assert A.rms_db(right, 1.2, 1.6, 48000) < -80                                  # hard-left pan
    assert A.rms_db(left, 1.0, 1.02, 48000) > A.rms_db(left, 1.2, 1.6, 48000) - 12  # override removed the fade-in


def test_bed_crossfade_is_configurable(lib: Library, tmp_path):
    add(lib, make_sine(tmp_path / "a.wav", 300, 3.0), "bed", loopable=True)
    add(lib, make_sine(tmp_path / "b.wav", 500, 3.0), "bed", loopable=True)
    v = make_silence(tmp_path / "v.wav", 20)
    rec = {"bed": "beds/a.wav", "beds": {"b": "beds/b.wav"}, "fade_in_s": 0, "fade_out_s": 0, "duck": None,
           "bed_crossfade_s": 5}
    r = mix(v, None, rec, cues=[Cue("bed", "b", time=10.0)], out=tmp_path / "o.wav", library=lib.root, work_dir=tmp_path / "wd")
    x = A.read_pcm(r.premix, 48000)
    a_only = A.read_pcm(r.premix, 48000, af="bandpass=f=300:width_type=h:w=60")
    # the crossfade is centred on the cue (7.5 s -> 12.5 s): at 9.5 s the old bed is still about half-level, and
    # with the default 1.5 s crossfade it would already be gone by 10.75 s
    assert A.rms_db(a_only, 9.5, 10.0, 48000) > A.rms_db(a_only, 2.0, 3.0, 48000) - 9
    assert A.rms_db(a_only, 14.0, 15.0, 48000) < A.rms_db(a_only, 2.0, 3.0, 48000) - 12   # filter leakage floor
    assert x is not None

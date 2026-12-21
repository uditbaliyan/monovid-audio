from __future__ import annotations

import pytest

from conftest import add, make_click, make_noise, make_silence, make_sine
from monovid_audio import Cue, Library, RecipeError, mix
from monovid_audio import analysis as A
from monovid_audio.recipe import load_recipe

pytestmark = pytest.mark.ffmpeg


def test_scare_recipe_validation():
    assert load_recipe({}).scare.gap_s == 0.7
    assert load_recipe({"scare": {"riser": None, "layers": ["drop"], "gap_s": 1}}).scare.layers == ("drop",)
    for bad in ({"gap": 1}, {"layers": "drop"}, {"gap_s": 99}, {"dip_db": 3}):
        with pytest.raises(RecipeError):
            load_recipe({"scare": bad})


def _setup(lib: Library, tmp_path):
    add(lib, make_sine(tmp_path / "bed.wav", 300, 3.0, amp=0.3), "bed", loopable=True)
    add(lib, make_noise(tmp_path / "riser.wav", 2.0), "stinger")
    add(lib, make_click(tmp_path / "hit.wav"), "stinger")
    add(lib, make_sine(tmp_path / "drop.wav", 60, 1.0), "stinger")
    return make_silence(tmp_path / "v.wav", 9)


def test_scare_riser_silence_hit(lib: Library, tmp_path):
    v = _setup(lib, tmp_path)
    rec = {"bed": "beds/bed.wav", "duck": None, "fade_in_s": 0, "fade_out_s": 0, "bed_gain_db": -10,
           "stingers": {"riser": "stingers/riser.wav", "hit": "stingers/hit.wav", "drop": "stingers/drop.wav"},
           "scare": {"gap_s": 0.8, "dip_db": -40, "layers": ["drop"]}}
    r = mix(v, None, rec, cues=[Cue("scare", "hit", time=6.0)], out=tmp_path / "o.wav", library=lib.root,
            work_dir=tmp_path / "w")
    placed = {s["name"]: s["placed_s"] for s in r.stingers}
    assert placed == {"riser": pytest.approx(3.2), "hit": 6.0, "drop": 6.0}        # riser ends 0.8 s before the hit
    bed = A.read_pcm(r.premix, 48000, af="lowpass=f=450,highpass=f=200")           # isolate the 300 Hz bed from stingers
    normal = A.rms_db(bed, 1.0, 2.0, 48000)
    assert A.rms_db(bed, 5.7, 5.95, 48000) < normal - 25                            # bed dipped inside the silence
    early, mid, late = (A.rms_db(bed, a, b, 48000) for a, b in ((6.05, 6.15), (6.5, 6.6), (7.5, 8.5)))
    assert early < mid < late and late > normal - 1                                # blooms back gradually after the hit


def test_scare_without_riser_and_short_lead_in_warns(lib: Library, tmp_path):
    v = _setup(lib, tmp_path)
    rec = {"stingers": {"riser": "stingers/riser.wav", "hit": "stingers/hit.wav"}, "duck": None}
    r = mix(v, None, rec, cues=[Cue("scare", "hit", time=1.0)], out=tmp_path / "o.wav", library=lib.root)
    assert any("riser is longer than the lead-in" in w for w in r.warnings)
    r2 = mix(v, None, {**rec, "scare": {"riser": None}}, cues=[Cue("scare", "hit", time=4.0)], out=tmp_path / "o2.wav",
             library=lib.root)
    assert [s["name"] for s in r2.stingers] == ["hit"]

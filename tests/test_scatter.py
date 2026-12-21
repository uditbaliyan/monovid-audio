from __future__ import annotations

import pytest

from conftest import add, make_click, make_sine, make_voice
from monovid_audio import Library, RecipeError, mix
from monovid_audio.recipe import load_recipe

pytestmark = pytest.mark.ffmpeg


def test_scatter_validation():
    r = load_recipe({"scatter": [{"sfx": "creak", "every_s": [8, 20], "gain_db": [-20, -12], "pan": 0.5, "seed": 3}]})
    rule = r.scatter[0]
    assert rule.sfx == ("creak",) and rule.every_s == (8.0, 20.0) and rule.pan == (0.5, 0.5) and rule.seed == 3
    for bad in ([{"sfx": []}], [{"sfx": "a", "every_s": [20, 8]}], [{"sfx": "a", "pan": [-2, 0]}], [{"sfx": "a", "x": 1}],
                [{"sfx": "a", "avoid_speech": "no"}], "creak", [{}]):
        with pytest.raises(RecipeError):
            load_recipe({"scatter": bad})


def _env(lib: Library, tmp_path):
    add(lib, make_click(tmp_path / "creak.wav"), "stinger")
    add(lib, make_sine(tmp_path / "drip.wav", 900, 0.5), "stinger")
    return make_voice(tmp_path / "v.wav", [(2.0, 6.0), (10.0, 14.0)], 30)


def _rec(**rule):
    base = {"sfx": ["creak", "drip"], "every_s": [1.5, 3.0], "gain_db": [-12, -6], "pan": [-0.6, 0.6], "seed": 7}
    return {"stingers": {"creak": "stingers/creak.wav", "drip": "stingers/drip.wav"}, "duck": None,
            "scatter": [{**base, **rule}]}


def test_scatter_is_seeded_varied_and_avoids_speech(lib: Library, tmp_path):
    v = _env(lib, tmp_path)
    a = mix(v, None, _rec(), out=tmp_path / "a.wav", library=lib.root)
    b = mix(v, None, _rec(), out=tmp_path / "b.wav", library=lib.root)
    c = mix(v, None, _rec(seed=8), out=tmp_path / "c.wav", library=lib.root)
    times = lambda r: [s["placed_s"] for s in r.stingers]                                   # noqa: E731
    assert times(a) == times(b) and times(a) != times(c)                                    # reproducible per seed
    assert len(times(a)) >= 6 and {s["name"] for s in a.stingers} == {"creak", "drip"}
    assert all(not (1.6 <= t <= 6.3 or 9.6 <= t <= 14.3) for t in times(a)), times(a)       # none inside speech (+ about 0.4 s margin)
    assert times(a) == sorted(times(a)) and times(a)[-1] < 29.5


def test_scatter_avoid_speech_off_and_limits(lib: Library, tmp_path):
    v = _env(lib, tmp_path)
    r = mix(v, None, _rec(avoid_speech=False, every_s=[2, 2], start_s=1, end_s=9, max_count=3), out=tmp_path / "o.wav",
            library=lib.root)
    assert [s["placed_s"] for s in r.stingers] == [3.0, 5.0, 7.0]                           # exact spacing, count cap


def test_scatter_keeps_scare_gaps_clean(lib: Library, tmp_path):
    from monovid_audio import Cue
    add(lib, make_sine(tmp_path / "hit.wav", 80, 1.0), "stinger")
    v = _env(lib, tmp_path)
    rec = _rec(every_s=[0.6, 1.0], max_count=200)
    rec["stingers"]["hit"] = "stingers/hit.wav"
    rec["scare"] = {"riser": None, "gap_s": 1.0}
    r = mix(v, None, rec, cues=[Cue("scare", "hit", time=20.0)], out=tmp_path / "o.wav", library=lib.root)
    ts = [s["placed_s"] for s in r.stingers if s["name"] != "hit"]
    assert len(ts) > 10 and all(not (18.5 <= t <= 21.5) for t in ts), ts

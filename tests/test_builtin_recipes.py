from __future__ import annotations

import pytest

from conftest import make_voice
from monovid_audio import Cue, mix

pytestmark = pytest.mark.ffmpeg


@pytest.mark.parametrize("recipe", ["horror_rain", "horror_rain_shorts", "horror_cinematic", "calm_room"])
def test_scare_cue_works_with_demo_assets_only(recipe, demo_lib, tmp_path):
    voice = make_voice(tmp_path / "v.wav", [(0.5, 2.0)], 6)
    r = mix(voice, recipe=recipe, cues=[Cue("scare", "hit", time=4.0)], out=tmp_path / "o.wav", library=demo_lib)
    assert [s["name"] for s in r.stingers if s["name"] == "hit"] == ["hit"]


def test_unducked_bed_is_reported(demo_lib, tmp_path):
    voice = make_voice(tmp_path / "v.wav", [(0.5, 2.0)], 3)
    r = mix(voice, recipe={"bed": "beds/rain_loop.wav"}, out=tmp_path / "o.wav", library=demo_lib)
    assert any("NOT ducked" in w for w in r.warnings)

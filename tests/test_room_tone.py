from __future__ import annotations

import pytest

from conftest import add, make_noise, make_silence
from monovid_audio import Library, RecipeError, mix
from monovid_audio import analysis as A
from monovid_audio.recipe import load_recipe

pytestmark = pytest.mark.ffmpeg


def test_room_tone_recipe_validation():
    assert load_recipe({}).room_tone is None
    assert load_recipe({"room_tone": "auto", "room_tone_gain_db": -30}).room_tone_gain_db == -30
    with pytest.raises(RecipeError):
        load_recipe({"room_tone": 5})
    with pytest.raises(RecipeError):
        load_recipe({"room_tone_gain_db": 99})


def test_auto_room_tone_fills_silence_and_is_not_ducked(tmp_path):
    v = make_silence(tmp_path / "v.wav", 30)                       # 30 s > the 24 s source: exercises the loop
    r = mix(v, None, {"room_tone": "auto", "room_tone_gain_db": -20, "duck": None, "fade_out_s": 1,
                      "loudness": {"target_lufs": -30}}, out=tmp_path / "o.wav", work_dir=tmp_path / "w")
    x = A.read_pcm(r.premix, 48000)
    for a, b in ((1.0, 3.0), (14.0, 16.0), (23.0, 25.0), (26.0, 28.0)):          # incl. across the loop seam
        assert A.rms_db(x, a, b, 48000) > -60, (a, b)
    assert abs(r.duration_s - 30) < 0.1


def test_library_room_tone_is_licensed_and_attributed(lib: Library, tmp_path):
    add(lib, make_noise(tmp_path / "room.wav", 5, "brown"), "bed", loopable=True)
    v = make_silence(tmp_path / "v.wav", 8)
    r = mix(v, None, {"room_tone": "beds/room.wav", "duck": None}, out=tmp_path / "o.wav", library=lib.root,
            work_dir=tmp_path / "w")
    assert any(a["role"] == "room_tone" for a in r.attribution)
    assert A.rms_db(A.read_pcm(r.premix, 48000), 2, 6, 48000) > -70

from __future__ import annotations

from pathlib import Path

import pytest

from monovid_audio import RecipeError, load_recipe
from monovid_audio.recipe import list_recipes


def test_builtins_load_and_targets():
    assert load_recipe("horror_rain").loudness.target_lufs == -16
    assert load_recipe("horror_rain_shorts").loudness.target_lufs == -14
    assert load_recipe("horror_rain_shorts").bed == "beds/rain_loop.wav"   # inherited via extends
    assert load_recipe("none").bed is None and load_recipe("none").duck is None
    assert load_recipe("calm_room").duck.ratio < load_recipe("horror_rain").duck.ratio
    assert {n for n, _ in list_recipes()} >= {"horror_rain", "horror_rain_shorts", "calm_room", "none"}


def test_unknown_key_did_you_mean():
    with pytest.raises(RecipeError) as ei:
        load_recipe({"bed_gian_db": -10})
    assert "bed_gain_db" in str(ei.value) and ei.value.field == "bed_gian_db"


def test_unknown_nested_key_and_range(tmp_path: Path):
    p = tmp_path / "r.yaml"
    p.write_text("name: x\nduck: {thresold: 0.1}\n")
    with pytest.raises(RecipeError) as ei:
        load_recipe(p)
    assert str(p) in str(ei.value) and "threshold" in str(ei.value) and ei.value.field == "duck.thresold"
    with pytest.raises(RecipeError):
        load_recipe({"duck": {"ratio": 99}})
    with pytest.raises(RecipeError):
        load_recipe({"bed_gain_db": "loud"})


def test_extends_cycle_and_search_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "recipes").mkdir()
    (tmp_path / "recipes" / "a.yaml").write_text("extends: b\n")
    (tmp_path / "recipes" / "b.yaml").write_text("extends: a\n")
    (tmp_path / "recipes" / "horror_rain.yaml").write_text("bed_gain_db: -3\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RecipeError, match="cycle"):
        load_recipe("a")
    assert load_recipe("horror_rain").bed_gain_db == -3     # ./recipes beats built-ins


def test_unknown_recipe_name_hint():
    with pytest.raises(RecipeError, match="horror_rain"):
        load_recipe("horor_rain")

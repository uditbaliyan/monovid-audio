"""Recipe loading and strict validation."""
from __future__ import annotations

import copy
import difflib
import os
from dataclasses import dataclass, field, replace
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from .errors import RecipeError

TOP_KEYS = {"name", "extends", "bed", "beds", "bed_gain_db", "duck", "loop_crossfade_s", "fade_in_s",
            "fade_out_s", "tail_s", "stingers", "stinger_gain_db", "loudness"}
DUCK_KEYS = {"threshold", "ratio", "attack_ms", "release_ms"}
LOUD_KEYS = {"target_lufs", "true_peak_db", "lra"}
DUCK_DEFAULT = {"threshold": 0.02, "ratio": 10.0, "attack_ms": 20.0, "release_ms": 500.0}
LOUD_DEFAULT = {"target_lufs": -16.0, "true_peak_db": -1.5, "lra": 11.0}
_NESTED = ("duck", "loudness", "stingers", "beds")


@dataclass(frozen=True)
class Duck:
    threshold: float = 0.02
    ratio: float = 10.0
    attack_ms: float = 20.0
    release_ms: float = 500.0


@dataclass(frozen=True)
class Loudness:
    target_lufs: float = -16.0
    true_peak_db: float = -1.5
    lra: float = 11.0


@dataclass(frozen=True)
class Recipe:
    name: str = "none"
    bed: str | None = None
    beds: dict[str, str] = field(default_factory=dict)
    bed_gain_db: float = -14.0
    duck: Duck | None = None
    loop_crossfade_s: float = 2.0
    fade_in_s: float = 1.5
    fade_out_s: float = 3.0
    tail_s: float = 0.0
    stingers: dict[str, str] = field(default_factory=dict)
    stinger_gain_db: float = -6.0
    loudness: Loudness = field(default_factory=Loudness)
    source: str = "<dict>"

    def with_tail(self, tail_s: float) -> Recipe:
        return replace(self, tail_s=tail_s)


def home() -> Path:
    return Path(os.environ.get("MONOVID_AUDIO_HOME") or Path.home() / ".monovid" / "audio")


def _unknown(keys: set[str], allowed: set[str], where: str, src: str) -> None:
    for k in sorted(map(str, keys - allowed)):
        hint = difflib.get_close_matches(k, sorted(allowed), n=1)
        raise RecipeError(f"unknown key {k!r}" + (f" (did you mean {hint[0]!r}?)" if hint else
                          f" (allowed: {', '.join(sorted(allowed))})"), src, f"{where}{k}")


def _num(d: dict[str, Any], key: str, src: str, lo: float, hi: float, where: str = "") -> float | None:
    if key not in d:
        return None
    v = d[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise RecipeError(f"must be a number, got {v!r}", src, where + key)
    if not lo <= v <= hi:
        raise RecipeError(f"{v} out of range [{lo}, {hi}]", src, where + key)
    return float(v)


def _name_map(d: Any, key: str, src: str) -> dict[str, str]:
    if d is None:
        return {}
    if not isinstance(d, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in d.items()):
        raise RecipeError("must be a mapping of name -> file path", src, key)
    return dict(d)


def validate(data: dict[str, Any], src: str = "<dict>") -> Recipe:
    """Validate a fully merged (no `extends`) recipe mapping."""
    if not isinstance(data, dict):
        raise RecipeError("recipe must be a mapping", src)
    _unknown(set(data), TOP_KEYS, "", src)
    kw: dict[str, Any] = {"source": src, "name": str(data.get("name", Path(src).stem or "recipe"))}
    bed = data.get("bed")
    if bed is not None and not isinstance(bed, str):
        raise RecipeError("must be a path string or null", src, "bed")
    kw["bed"] = bed
    kw["beds"], kw["stingers"] = _name_map(data.get("beds"), "beds", src), _name_map(data.get("stingers"), "stingers", src)
    for key, lo, hi in (("bed_gain_db", -80, 24), ("loop_crossfade_s", 0, 60), ("fade_in_s", 0, 600),
                        ("fade_out_s", 0, 600), ("tail_s", 0, 600), ("stinger_gain_db", -80, 24)):
        v = _num(data, key, src, lo, hi)
        if v is not None:
            kw[key] = v
    duck = data.get("duck")
    if duck in (None, False):
        kw["duck"] = None
    else:
        if not isinstance(duck, dict):
            raise RecipeError("must be a mapping or null", src, "duck")
        _unknown(set(duck), DUCK_KEYS, "duck.", src)
        merged = dict(DUCK_DEFAULT)
        for key, lo, hi in (("threshold", 0.000976563, 1), ("ratio", 1, 20), ("attack_ms", 0.01, 2000),
                            ("release_ms", 0.01, 9000)):
            v = _num(duck, key, src, lo, hi, "duck.")
            if v is not None:
                merged[key] = v
        kw["duck"] = Duck(**merged)
    loud = data.get("loudness") or {}
    if not isinstance(loud, dict):
        raise RecipeError("must be a mapping", src, "loudness")
    _unknown(set(loud), LOUD_KEYS, "loudness.", src)
    lm = dict(LOUD_DEFAULT)
    for key, lo, hi in (("target_lufs", -70, -5), ("true_peak_db", -9, 0), ("lra", 1, 50)):
        v = _num(loud, key, src, lo, hi, "loudness.")
        if v is not None:
            lm[key] = v
    kw["loudness"] = Loudness(**lm)
    return Recipe(**kw)


def search_dirs() -> list[Path]:
    return [Path("recipes"), home() / "recipes"]


def _builtin_dir() -> Any:
    return resources.files("monovid_audio") / "recipes"


def list_recipes() -> list[tuple[str, str]]:
    seen: dict[str, str] = {}
    for d in search_dirs():
        if d.is_dir():
            for p in sorted([*d.glob("*.yaml"), *d.glob("*.yml")]):
                seen.setdefault(p.stem, str(p))
    for p in sorted(_builtin_dir().iterdir(), key=lambda x: x.name):
        if p.name.endswith(".yaml"):
            seen.setdefault(p.name[:-5], "built-in")
    return sorted(seen.items())


def _find(name: str) -> tuple[str, str]:
    """Return (source label, yaml text) for a recipe name or path."""
    p = Path(name).expanduser()
    if p.suffix in (".yaml", ".yml") or p.is_file():
        if not p.is_file():
            raise RecipeError("recipe file not found", p)
        return str(p), p.read_text(encoding="utf-8")
    for d in search_dirs():
        for ext in (".yaml", ".yml"):
            cand = d / f"{name}{ext}"
            if cand.is_file():
                return str(cand), cand.read_text(encoding="utf-8")
    bi = _builtin_dir() / f"{name}.yaml"
    if bi.is_file():
        return f"built-in:{name}", bi.read_text(encoding="utf-8")
    known = [n for n, _ in list_recipes()]
    hint = difflib.get_close_matches(name, known, n=1)
    raise RecipeError(f"recipe {name!r} not found" + (f" (did you mean {hint[0]!r}?)" if hint else "")
                      + f"; searched ./recipes, {home() / 'recipes'}, built-ins", name)


def _merge(base: dict[str, Any], top: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in top.items():
        if k in _NESTED and isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_raw(name: str, chain: tuple[str, ...]) -> tuple[str, dict[str, Any]]:
    src, text = _find(name)
    if src in chain:
        raise RecipeError(f"`extends` cycle: {' -> '.join((*chain, src))}", src, "extends")
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        raise RecipeError(f"invalid YAML: {e}", src) from e
    if not isinstance(data, dict):
        raise RecipeError("recipe must be a mapping", src)
    parent = data.get("extends")
    if parent is not None:
        if not isinstance(parent, str):
            raise RecipeError("must be a recipe name or path", src, "extends")
        _, base = _load_raw(parent, (*chain, src))
        data = _merge(base, {k: v for k, v in data.items() if k != "extends"})
    return src, data


def load_recipe(spec: str | Path | dict[str, Any] | Recipe) -> Recipe:
    if isinstance(spec, Recipe):
        return spec
    if isinstance(spec, dict):
        data = dict(spec)
        if isinstance(data.get("extends"), str):
            _, base = _load_raw(data["extends"], ())
            data = _merge(base, {k: v for k, v in data.items() if k != "extends"})
        return validate(data, "<dict>")
    src, data = _load_raw(str(spec), ())
    return validate(data, src)

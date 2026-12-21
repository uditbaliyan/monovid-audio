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
            "fade_out_s", "tail_s", "stingers", "stinger_gain_db", "loudness", "voice", "room_tone", "room_tone_gain_db", "scare",
            "stinger_fade_in_s", "stinger_fade_out_s", "stinger_lead_s", "stinger_overrides", "bed_crossfade_s", "scatter", "layers"}
LAYER_KEYS = {"file", "gain_db", "start_s", "end_s", "fade_s"}
SCATTER_KEYS = {"sfx", "every_s", "gain_db", "pan", "start_s", "end_s", "avoid_speech", "seed", "max_count"}
SCARE_KEYS = {"riser", "gap_s", "dip_db", "dip_in_s", "dip_out_s", "layers"}
STING_KEYS = {"fade_in_s", "fade_out_s", "lead_s", "gain_db", "pan"}
VOICE_KEYS = {"preset", "highpass_hz", "warmth_db", "mud_cut_db", "presence_db", "deess", "compress_ratio",
              "reverb_db", "reverb_s"}
VOICE_PRESETS: dict[str, dict[str, float]] = {
    "horror": {"highpass_hz": 75.0, "warmth_db": 3.5, "mud_cut_db": -2.0, "presence_db": 1.0, "deess": 0.35,
               "compress_ratio": 3.0, "reverb_db": -14.0, "reverb_s": 1.6},
    "clean": {"highpass_hz": 70.0, "warmth_db": 1.5, "mud_cut_db": -1.0, "presence_db": 1.5, "deess": 0.3,
              "compress_ratio": 2.5, "reverb_db": -30.0, "reverb_s": 0.0},
}
DUCK_KEYS = {"threshold", "ratio", "attack_ms", "release_ms"}
LOUD_KEYS = {"target_lufs", "true_peak_db", "lra"}
DUCK_DEFAULT = {"threshold": 0.02, "ratio": 10.0, "attack_ms": 20.0, "release_ms": 500.0}
LOUD_DEFAULT = {"target_lufs": -16.0, "true_peak_db": -1.5, "lra": 11.0}
_NESTED = ("duck", "loudness", "stingers", "beds", "voice", "scare")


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
class Voice:
    """Narration processing applied before ducking: EQ, de-esser, compressor, short dark reverb."""
    highpass_hz: float = 75.0
    warmth_db: float = 3.5        # low shelf-ish bell at 140 Hz
    mud_cut_db: float = -2.0      # bell at 320 Hz
    presence_db: float = 1.0      # bell at 3 kHz
    deess: float = 0.35           # 0 disables
    compress_ratio: float = 3.0   # 1 disables
    reverb_db: float = -14.0      # wet level relative to dry
    reverb_s: float = 1.6         # 0 disables the reverb


@dataclass(frozen=True)
class Scare:
    """How a `scare` cue is built: riser -> short silence (bed dipped, room tone kept) -> hit at the cue time."""
    riser: str | None = "riser"       # stinger name; None = no riser
    gap_s: float = 0.7                # silence between the end of the riser and the hit
    dip_db: float = -30.0             # bed level during the gap
    dip_in_s: float = 0.4             # the bed eases down over this long when the gap opens
    dip_out_s: float = 1.0            # ...and blooms back over this long AFTER the hit (no snap)
    layers: tuple[str, ...] = ()      # extra stingers fired together with the hit (e.g. a sub drop)


@dataclass(frozen=True)
class ScatterRule:
    """Irregular one-shots (a creak, a drip, a distant thump) dropped into the gaps between sentences."""
    sfx: tuple[str, ...]
    every_s: tuple[float, float] = (10.0, 30.0)
    gain_db: tuple[float, float] = (0.0, 0.0)     # random extra gain on top of stinger_gain_db
    pan: tuple[float, float] = (0.0, 0.0)         # random pan in [-1, 1]
    start_s: float = 0.0
    end_s: float | None = None
    avoid_speech: bool = True
    seed: int = 0
    max_count: int = 40


@dataclass(frozen=True)
class Layer:
    """An extra looping ambience that runs together with the bed (ducked with it, gain relative to the bed)."""
    file: str
    gain_db: float = -6.0
    start_s: float = 0.0
    end_s: float | None = None
    fade_s: float = 4.0               # eases in at start_s and out at end_s (or the end of the mix)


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
    voice: Voice | None = None
    room_tone: str | None = None        # library ref, or "auto" for a synthesized room tone
    room_tone_gain_db: float = -34.0
    scare: Scare = field(default_factory=Scare)
    bed_crossfade_s: float = 1.5
    scatter: tuple[ScatterRule, ...] = ()
    layers: tuple[Layer, ...] = ()
    stinger_fade_in_s: float = 0.0       # every stinger eases in over this long (0 = as recorded)
    stinger_fade_out_s: float = 0.0      # ...and eases out over this long before its end
    stinger_lead_s: float = 0.0          # start stingers this much early so their body lands on the cue
    stinger_overrides: dict[str, dict[str, float]] = field(default_factory=dict)
    source: str = "<dict>"

    def with_tail(self, tail_s: float) -> Recipe:
        return replace(self, tail_s=tail_s)

    def sting_opts(self, name: str) -> dict[str, float]:
        """Effective fade/lead/gain/pan for one stinger: recipe-wide defaults overlaid with its override."""
        o = {"fade_in_s": self.stinger_fade_in_s, "fade_out_s": self.stinger_fade_out_s, "lead_s": self.stinger_lead_s,
             "gain_db": 0.0, "pan": 0.0}
        o.update(self.stinger_overrides.get(name, {}))
        return o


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
    rt = data.get("room_tone")
    if rt is not None and not isinstance(rt, str):
        raise RecipeError('must be a path/name string, "auto" or null', src, "room_tone")
    kw["room_tone"] = rt
    kw["beds"], kw["stingers"] = _name_map(data.get("beds"), "beds", src), _name_map(data.get("stingers"), "stingers", src)
    for key, lo, hi in (("bed_gain_db", -80, 24), ("room_tone_gain_db", -80, 24), ("bed_crossfade_s", 0.1, 20),
                        ("stinger_fade_in_s", 0, 10), ("stinger_fade_out_s", 0, 20), ("stinger_lead_s", 0, 10),
                        ("loop_crossfade_s", 0, 60), ("fade_in_s", 0, 600), ("fade_out_s", 0, 600), ("tail_s", 0, 600),
                        ("stinger_gain_db", -80, 24)):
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
    kw["voice"] = _voice(data.get("voice"), src)
    kw["scare"] = _scare(data.get("scare"), src)
    kw["stinger_overrides"] = _overrides(data.get("stinger_overrides"), src)
    kw["scatter"] = _scatter(data.get("scatter"), src)
    kw["layers"] = _layers(data.get("layers"), src)
    return Recipe(**kw)


def _layers(v: Any, src: str) -> tuple[Layer, ...]:
    if v is None:
        return ()
    if not isinstance(v, list):
        raise RecipeError("must be a list of layers", src, "layers")
    out: list[Layer] = []
    for i, r in enumerate(v):
        w = f"layers[{i}]."
        if not isinstance(r, dict):
            raise RecipeError("each layer must be a mapping", src, f"layers[{i}]")
        _unknown(set(r), LAYER_KEYS, w, src)
        if not isinstance(r.get("file"), str):
            raise RecipeError("a layer needs a `file` (library path or name)", src, w + "file")
        kw: dict[str, Any] = {"file": r["file"]}
        for key, lo, hi in (("gain_db", -60, 24), ("start_s", 0, 36000), ("end_s", 0, 36000), ("fade_s", 0, 120)):
            x = _num(r, key, src, lo, hi, w)
            if x is not None:
                kw[key] = x
        if kw.get("end_s") is not None and kw["end_s"] <= kw.get("start_s", 0.0):
            raise RecipeError("end_s must be after start_s", src, w + "end_s")
        out.append(Layer(**kw))
    return tuple(out)


def _range(v: Any, src: str, where: str, lo: float, hi: float) -> tuple[float, float]:
    """A number or a [low, high] pair, both within [lo, hi]."""
    pair = v if isinstance(v, list) else [v, v]
    if len(pair) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in pair):
        raise RecipeError("must be a number or a [low, high] pair", src, where)
    a, b = float(pair[0]), float(pair[1])
    if not (lo <= a <= b <= hi):
        raise RecipeError(f"{pair} must satisfy {lo} <= low <= high <= {hi}", src, where)
    return a, b


def _scatter(v: Any, src: str) -> tuple[ScatterRule, ...]:
    if v is None:
        return ()
    if not isinstance(v, list):
        raise RecipeError("must be a list of rules", src, "scatter")
    out: list[ScatterRule] = []
    for i, r in enumerate(v):
        w = f"scatter[{i}]."
        if not isinstance(r, dict):
            raise RecipeError("each rule must be a mapping", src, f"scatter[{i}]")
        _unknown(set(r), SCATTER_KEYS, w, src)
        names = r.get("sfx")
        names = [names] if isinstance(names, str) else names
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise RecipeError("must be a stinger name or a non-empty list of names", src, w + "sfx")
        kw: dict[str, Any] = {"sfx": tuple(names)}
        if "every_s" in r:
            kw["every_s"] = _range(r["every_s"], src, w + "every_s", 0.5, 3600)
        if "gain_db" in r:
            kw["gain_db"] = _range(r["gain_db"], src, w + "gain_db", -60, 24)
        if "pan" in r:
            kw["pan"] = _range(r["pan"], src, w + "pan", -1, 1)
        for key, lo, hi in (("start_s", 0, 36000), ("end_s", 0, 36000), ("seed", 0, 2**31), ("max_count", 1, 500)):
            x = _num(r, key, src, lo, hi, w)
            if x is not None:
                kw[key] = int(x) if key in ("seed", "max_count") else x
        if "avoid_speech" in r:
            if not isinstance(r["avoid_speech"], bool):
                raise RecipeError("must be true or false", src, w + "avoid_speech")
            kw["avoid_speech"] = r["avoid_speech"]
        out.append(ScatterRule(**kw))
    return tuple(out)


def _overrides(v: Any, src: str) -> dict[str, dict[str, float]]:
    if v is None:
        return {}
    if not isinstance(v, dict) or not all(isinstance(k, str) and isinstance(x, dict) for k, x in v.items()):
        raise RecipeError("must be a mapping of stinger name -> options", src, "stinger_overrides")
    out: dict[str, dict[str, float]] = {}
    for name, o in v.items():
        _unknown(set(o), STING_KEYS, f"stinger_overrides.{name}.", src)
        got: dict[str, float] = {}
        for key, lo, hi in (("fade_in_s", 0, 10), ("fade_out_s", 0, 20), ("lead_s", 0, 10), ("gain_db", -60, 24), ("pan", -1, 1)):
            x = _num(o, key, src, lo, hi, f"stinger_overrides.{name}.")
            if x is not None:
                got[key] = x
        out[name] = got
    return out


def _scare(v: Any, src: str) -> Scare:
    if v is None:
        return Scare()
    if not isinstance(v, dict):
        raise RecipeError("must be a mapping", src, "scare")
    _unknown(set(v), SCARE_KEYS, "scare.", src)
    kw: dict[str, Any] = {}
    if "riser" in v:
        if v["riser"] is not None and not isinstance(v["riser"], str):
            raise RecipeError("must be a stinger name or null", src, "scare.riser")
        kw["riser"] = v["riser"]
    if "layers" in v:
        lay = v["layers"]
        if not isinstance(lay, list) or not all(isinstance(x, str) for x in lay):
            raise RecipeError("must be a list of stinger names", src, "scare.layers")
        kw["layers"] = tuple(lay)
    for key, lo, hi in (("gap_s", 0, 10), ("dip_db", -80, 0), ("dip_in_s", 0.01, 10), ("dip_out_s", 0.01, 20)):
        x = _num(v, key, src, lo, hi, "scare.")
        if x is not None:
            kw[key] = x
    return Scare(**kw)


def _voice(v: Any, src: str) -> Voice | None:
    if v in (None, False):
        return None
    if isinstance(v, str):
        v = {"preset": v}
    if not isinstance(v, dict):
        raise RecipeError("must be a preset name or a mapping", src, "voice")
    _unknown(set(v), VOICE_KEYS, "voice.", src)
    merged: dict[str, float] = dict(VOICE_PRESETS["horror"])
    if "preset" in v:
        if v["preset"] not in VOICE_PRESETS:
            raise RecipeError(f"unknown preset {v['preset']!r} (allowed: {', '.join(sorted(VOICE_PRESETS))})", src, "voice.preset")
        merged = dict(VOICE_PRESETS[v["preset"]])
    for key, lo, hi in (("highpass_hz", 20, 400), ("warmth_db", -12, 12), ("mud_cut_db", -12, 12), ("presence_db", -12, 12),
                        ("deess", 0, 1), ("compress_ratio", 1, 20), ("reverb_db", -60, 0), ("reverb_s", 0, 6)):
        x = _num(v, key, src, lo, hi, "voice.")
        if x is not None:
            merged[key] = x
    return Voice(**merged)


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

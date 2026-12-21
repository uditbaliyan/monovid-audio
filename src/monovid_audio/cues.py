"""Cue parsing and time resolution (sfx / bed / scare only; everything else is ignored)."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import MonovidAudioError

HANDLED = ("sfx", "bed", "scare")
_ARGS = re.compile(r"^\s*([^\s@]+)\s*(?:@\s*([+-]?\d+(?:\.\d+)?|[+-]?\.\d+))?\s*$")


@dataclass(frozen=True)
class Cue:
    kind: str
    args: str
    time: float | None = None        # absolute seconds; wins over word_index
    word_index: int | None = None    # index of the NEXT spoken word after the cue


@dataclass(frozen=True)
class ResolvedCue:
    kind: str
    name: str
    base_s: float
    offset_s: float

    @property
    def requested_s(self) -> float:
        return self.base_s + self.offset_s


def parse_args(args: str) -> tuple[str, float]:
    """'door_creak @0.5' -> ('door_creak', 0.5)."""
    m = _ARGS.match(args or "")
    if not m:
        raise ValueError(f"bad cue arguments {args!r} (expected 'name' or 'name @seconds')")
    return m.group(1), float(m.group(2) or 0.0)


def load_words(words: str | Path | dict[str, Any] | None) -> dict[str, Any] | None:
    if words is None:
        return None
    if isinstance(words, dict):
        return _check_words(words)
    p = Path(words)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise MonovidAudioError(f"words file not found: {p}") from e
    except json.JSONDecodeError as e:
        raise MonovidAudioError(f"words file is not valid JSON: {p}: {e}") from e
    if not isinstance(data, dict):
        raise MonovidAudioError(f"words file must be a JSON object: {p}")
    return _check_words(data)


def _check_words(data: dict[str, Any]) -> dict[str, Any]:
    wl = data.get("words") or []
    if not isinstance(wl, list):
        raise MonovidAudioError("words: 'words' must be a list")
    for i, w in enumerate(wl):
        try:
            float(w["start"]), float(w["end"])
        except (KeyError, TypeError, ValueError) as e:
            raise MonovidAudioError(f"words[{i}] needs numeric 'start' and 'end', got {w!r}") from e
    return data


def cues_from_words(words: dict[str, Any] | None) -> list[Cue]:
    out: list[Cue] = []
    for c in ((words or {}).get("meta") or {}).get("cues") or []:
        if isinstance(c, dict) and "kind" in c:
            idx = c.get("index")
            try:
                word_index = int(idx) if idx is not None else None
            except (TypeError, ValueError) as e:
                raise MonovidAudioError(f"cue index must be an integer, got {idx!r}") from e
            out.append(Cue(str(c["kind"]), str(c.get("args", "")), word_index=word_index))
    return out


def resolve_cues(cues: Sequence[Cue], words: dict[str, Any] | None, voice_s: float,
                 warnings: list[str]) -> list[ResolvedCue]:
    wl = list((words or {}).get("words") or [])
    out: list[ResolvedCue] = []
    for c in cues:
        kind = c.kind.strip().lower()
        if kind not in HANDLED:
            continue
        try:
            name, off = parse_args(c.args)
        except ValueError as e:
            warnings.append(f"ignored {kind} cue: {e}")
            continue
        if c.time is not None:
            base = float(c.time)
        elif c.word_index is not None and wl:
            base = voice_s if c.word_index >= len(wl) else float(wl[max(c.word_index, 0)]["start"])
        else:
            warnings.append(f"ignored {kind} cue {name!r}: no time and no words.json to resolve word_index")
            continue
        out.append(ResolvedCue(kind, name, base, off))
    return sorted(out, key=lambda r: r.requested_s)

from __future__ import annotations

import pytest

from monovid_audio.cues import Cue, cues_from_words, parse_args, resolve_cues


def test_parse_args():
    assert parse_args("door_creak") == ("door_creak", 0.0)
    assert parse_args("door_creak @0.5") == ("door_creak", 0.5)
    assert parse_args("hit@-0.25") == ("hit", -0.25)
    with pytest.raises(ValueError):
        parse_args("two words here")


def test_resolution_rules():
    words = {"words": [{"start": 1.0, "end": 1.4}, {"start": 2.0, "end": 2.5}],
             "meta": {"cues": [{"index": 1, "kind": "sfx", "args": "hit @0.5"},
                               {"index": 0, "kind": "scene", "args": "a forest"},
                               {"index": 2, "kind": "bed", "args": "wind"}]}}
    warns: list[str] = []
    r = resolve_cues(cues_from_words(words), words, 3.0, warns)
    assert [(c.kind, c.name, round(c.requested_s, 3)) for c in r] == [("sfx", "hit", 2.5), ("bed", "wind", 3.0)]
    assert warns == []                                   # `scene` ignored silently
    r2 = resolve_cues([Cue("sfx", "x", time=4.0), Cue("sfx", "y")], None, 5.0, warns)
    assert len(r2) == 1 and r2[0].base_s == 4.0 and len(warns) == 1

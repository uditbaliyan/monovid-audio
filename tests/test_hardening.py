import json

import pytest

from monovid_audio import MonovidAudioError
from monovid_audio.cues import cues_from_words, load_words
from monovid_audio.library import Library
from monovid_audio.mixer import _guard_output, _muxer


def test_output_never_overwrites_input(tmp_path):
    voice = tmp_path / "v.wav"
    voice.write_bytes(b"x")
    with pytest.raises(MonovidAudioError, match="overwrite"):
        _guard_output(tmp_path / "." / "v.wav", [voice])


@pytest.mark.parametrize("name", ["a.m4a", "a.aac", "a.mp3"])
def test_muxer_left_to_suffix(tmp_path, name):
    assert _muxer(tmp_path / name) == []


@pytest.mark.parametrize("words", [{"words": [{"w": "hi"}]}, {"words": "hi"}, {"words": [{"start": "x", "end": 1}]}])
def test_bad_words_raise_cleanly(tmp_path, words):
    p = tmp_path / "w.json"
    p.write_text(json.dumps(words))
    with pytest.raises(MonovidAudioError):
        load_words(p)


def test_bad_cue_index():
    with pytest.raises(MonovidAudioError):
        cues_from_words({"meta": {"cues": [{"kind": "sfx", "index": "x"}]}})


def test_swapped_file_loses_license(tmp_path):
    (tmp_path / "beds").mkdir()
    f = tmp_path / "beds" / "a.wav"
    f.write_bytes(b"new content")
    (tmp_path / "index.yaml").write_text("- {file: beds/a.wav, kind: bed, license: cc0, sha256: deadbeef}\n")
    assert Library(tmp_path).find(f) is None


def test_incomplete_index_entry(tmp_path):
    (tmp_path / "index.yaml").write_text("- {license: cc0}\n")
    with pytest.raises(MonovidAudioError, match="file"):
        Library(tmp_path).assets()


@pytest.mark.parametrize("flags", ["TSC", "..C", "TS", ".."])
def test_filter_list_parses_old_and_new_ffmpeg(monkeypatch, flags):
    from monovid_audio import ff

    out = f"Filters:\n  T.. = Timeline support\n {flags} amix              N->A       Audio mixing.\n"
    monkeypatch.setattr(ff, "binary", lambda n: n)
    monkeypatch.setattr(ff, "run", lambda cmd: type("P", (), {"stdout": out})())
    ff.filters.cache_clear()
    try:
        assert ff.filters() == {"amix"}
    finally:
        ff.filters.cache_clear()

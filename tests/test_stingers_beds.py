from __future__ import annotations

import pytest

from conftest import add, make_click, make_silence, make_sine, words_for
from monovid_audio import Cue, Library, MissingAssetError, mix
from monovid_audio import analysis as A

pytestmark = pytest.mark.ffmpeg


def test_stinger_onsets_within_50ms(lib: Library, tmp_path):                      # criterion 5
    add(lib, make_click(tmp_path / "click.wav"), "stinger")
    v = make_silence(tmp_path / "v.wav", 8)
    bursts = [(1.0, 1.5), (3.0, 3.5), (5.0, 5.5)]
    cues = [{"index": 0, "kind": "sfx", "args": "click"},            # at word 0 start = 1.0
            {"index": 1, "kind": "sfx", "args": "click @0.5"},       # 3.5
            {"index": 2, "kind": "sfx", "args": "click @-0.25"}]     # 4.75
    rec = {"stingers": {"click": "stingers/click.wav"}, "stinger_gain_db": -6, "duck": None}
    r = mix(v, words_for(bursts, cues), rec, out=tmp_path / "o.wav", library=lib.root)
    x = A.read_pcm(r.out, sr=48000)
    targets = [1.0, 3.5, 4.75]
    for tgt in targets:
        got = A.onset_time(x, 48000, after=tgt - 0.2, rel=0.2)
        assert got is not None and abs(got - tgt) <= 0.05, (tgt, got)
    assert [round(s["placed_s"], 3) for s in r.stingers] == targets
    assert abs(r.duration_s - 8) < 0.05


def test_stinger_clamping_and_past_end_warning(lib: Library, tmp_path):
    add(lib, make_click(tmp_path / "click.wav"), "stinger")
    v = make_silence(tmp_path / "v.wav", 3)
    cues = [Cue("sfx", "click @-5", time=1.0), Cue("sfx", "click", time=2.95), Cue("scene", "forest", time=0.5)]
    r = mix(v, None, {"stingers": {"click": "stingers/click.wav"}}, cues=cues, out=tmp_path / "o.wav", library=lib.root)
    assert [s["placed_s"] for s in r.stingers] == [0.0, 2.95]
    assert [s["requested_s"] for s in r.stingers] == [-4.0, 2.95]
    assert any("runs past the end" in w for w in r.warnings)
    assert r.duration_s >= 3.0 - 0.05


def test_stinger_not_ducked(lib: Library, tmp_path):
    """Stinger played over loud speech keeps its level (ducking touches only the bed)."""
    add(lib, make_click(tmp_path / "click.wav"), "stinger")
    from conftest import make_voice
    v = make_voice(tmp_path / "v.wav", [(0.5, 5.5)], 6, amp=0.3)
    quiet = make_silence(tmp_path / "q.wav", 6)
    rec = {"stingers": {"click": "stingers/click.wav"}, "duck": None, "loudness": {"target_lufs": -20}}
    cue = [Cue("sfx", "click", time=3.0)]
    a = mix(v, None, rec, cues=cue, out=tmp_path / "a.wav", library=lib.root, work_dir=tmp_path / "wa")
    b = mix(quiet, None, rec, cues=cue, out=tmp_path / "b.wav", library=lib.root, work_dir=tmp_path / "wb")
    pa = A.read_pcm(a.premix, 48000, af="highpass=f=800")        # click is 1 kHz, voice 220 Hz
    pb = A.read_pcm(b.premix, 48000, af="highpass=f=800")
    assert abs(A.rms_db(pa, 3.0, 3.02, 48000) - A.rms_db(pb, 3.0, 3.02, 48000)) < 0.5


def test_bed_switch_crossfades_without_clicks(lib: Library, tmp_path):            # criterion 6
    add(lib, make_sine(tmp_path / "a.wav", 300, 3.0), "bed", loopable=True)
    add(lib, make_sine(tmp_path / "b.wav", 500, 3.0), "bed", loopable=True)
    v = make_silence(tmp_path / "v.wav", 9)
    rec = {"bed": "beds/a.wav", "fade_in_s": 0, "fade_out_s": 0, "duck": None}
    r = mix(v, None, rec, cues=[Cue("bed", "b", time=4.0)], out=tmp_path / "o.wav", library=lib.root)
    assert [(b["name"], b["start_s"]) for b in r.beds] == [("a", 0.0), ("b", 4.0)]
    x = A.read_pcm(r.out, sr=48000)
    step_a = A.max_step(x, 0.5, 2.5, 48000)
    step_b = A.max_step(x, 5.5, 8.0, 48000)
    assert step_b > step_a * 1.4                                   # the bed really switched (500 Hz vs 300 Hz)
    assert A.max_step(x, 2.5, 5.5, 48000) <= step_b * 1.05         # no jump across the 1.5 s join
    assert abs(r.duration_s - 9) < 0.05


def test_first_bed_cue_starts_at_zero_without_default(lib: Library, tmp_path):
    add(lib, make_sine(tmp_path / "a.wav", 300, 3.0), "bed", loopable=True)
    v = make_silence(tmp_path / "v.wav", 5)
    r = mix(v, None, {"duck": None}, cues=[Cue("bed", "a", time=2.0)], out=tmp_path / "o.wav", library=lib.root)
    assert r.beds[0]["start_s"] == 0.0 and r.beds[0]["name"] == "a"
    assert A.rms_db(A.read_pcm(r.out), 0.1, 0.5) > -50              # bed already audible at t≈0


def test_bed_cue_too_close_to_end_is_dropped(lib: Library, tmp_path):
    add(lib, make_sine(tmp_path / "a.wav", 300, 3.0), "bed", loopable=True)
    add(lib, make_sine(tmp_path / "b.wav", 500, 3.0), "bed", loopable=True)
    v = make_silence(tmp_path / "v.wav", 5)
    r = mix(v, None, {"bed": "beds/a.wav", "duck": None}, cues=[Cue("bed", "b", time=4.9)],
            out=tmp_path / "o.wav", library=lib.root)
    assert len(r.beds) == 1 and any("dropped" in w for w in r.warnings)


def test_missing_asset_error_details(lib: Library, tmp_path):                      # criterion 8
    v = make_silence(tmp_path / "v.wav", 3)
    rec = {"stingers": {"x": "stingers/nope.wav"}}
    with pytest.raises(MissingAssetError) as ei:
        mix(v, None, rec, cues=[Cue("sfx", "x", time=1.0)], out=tmp_path / "o.wav", library=lib.root)
    e = ei.value
    assert e.asset == "stingers/nope.wav" and e.field == "stingers.x"
    assert any(str(lib.root) in p for p in e.searched) and "nope.wav" in str(e)
    with pytest.raises(MissingAssetError) as ei2:
        mix(v, None, {"bed": "beds/ghost.wav"}, out=tmp_path / "o.wav", library=lib.root)
    assert ei2.value.field == "bed"


def test_many_stingers_use_filter_script(lib: Library, tmp_path):
    add(lib, make_click(tmp_path / "click.wav"), "stinger")
    v = make_silence(tmp_path / "v.wav", 20)
    cues = [Cue("sfx", "click", time=0.1 * i) for i in range(150)]
    rec = {"stingers": {"click": "stingers/click.wav"}, "duck": None}
    r = mix(v, None, rec, cues=cues, out=tmp_path / "o.wav", library=lib.root, work_dir=tmp_path / "wd")
    assert {"-filter_complex_script", "-/filter_complex"} & set(r.ffmpeg_cmd) and (tmp_path / "wd" / "graph.ffscript").exists()
    assert len(r.stingers) == 150 and abs(r.duration_s - 20) < 0.05

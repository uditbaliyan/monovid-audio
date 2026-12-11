from __future__ import annotations

import socket
from pathlib import Path

import pytest

from conftest import add, make_noise, make_silence, make_sine, make_voice, words_for
from monovid_audio import FFmpegError, Library, mix
from monovid_audio import analysis as A
from monovid_audio.recipe import load_recipe

pytestmark = pytest.mark.ffmpeg
BURSTS = [(1.0, 3.0), (5.0, 8.0)]


def bed_recipe(**kw):
    r = {"bed": "beds/noise.wav", "bed_gain_db": -14, "fade_in_s": 0, "fade_out_s": 0,
         "duck": {"threshold": 0.02, "ratio": 10, "attack_ms": 20, "release_ms": 500}}
    r.update(kw)
    return r


@pytest.fixture()
def noise_lib(lib: Library, tmp_path: Path) -> Library:
    add(lib, make_noise(tmp_path / "noise.wav", 6, "white"), "bed")
    return lib


def test_duration_equals_voice_plus_tail(noise_lib, tmp_path):                 # criterion 1
    v = make_voice(tmp_path / "v.wav", BURSTS, 10)
    for tail in (0.0, 2.0):
        r = mix(v, words_for(BURSTS), bed_recipe(tail_s=tail), out=tmp_path / f"o{tail}.wav", library=noise_lib.root)
        assert abs(r.duration_s - (10 + tail)) < 0.05
        assert abs(A.read_pcm(r.out).__len__() / 16000 - (10 + tail)) < 0.05
    # the tail is bed-only, not cut: audible energy after the voice ends
    pcm = A.read_pcm(r.out)
    assert A.rms_db(pcm, 10.5, 11.5) > -60


def test_voice_unchanged_without_bed(tmp_path):                                  # criterion 2
    v = make_voice(tmp_path / "v.wav", BURSTS, 10, ch=1)
    r = mix(v, words_for(BURSTS), "none", out=tmp_path / "o.wav", work_dir=tmp_path / "wd")
    assert r.voice_delta_db is not None and abs(r.voice_delta_db) < 0.5
    assert r.norm_mode in ("loudnorm-2pass", "gain+limiter", "limiter-only")


def test_bed_ducks_at_least_8db(noise_lib, tmp_path):                            # criterion 3
    v = make_voice(tmp_path / "v.wav", BURSTS, 10)
    silent = make_silence(tmp_path / "s.wav", 10)
    w = words_for(BURSTS)
    a = mix(v, w, bed_recipe(), out=tmp_path / "a.wav", library=noise_lib.root, work_dir=tmp_path / "wa")
    b = mix(silent, w, bed_recipe(), out=tmp_path / "b.wav", library=noise_lib.root, work_dir=tmp_path / "wb")
    assert a.bed_reduction_db is not None and a.bed_reduction_db >= 8
    # independent check: > 2 kHz holds only bed (voice is a 220 Hz sine); compare ducked vs un-ducked premix
    af = "highpass=f=2000"
    pa, pb = A.read_pcm(a.premix, af=af), A.read_pcm(b.premix, af=af)
    drop = [A.rms_db(pb, s, e) - A.rms_db(pa, s, e) for s, e in A.voiced_windows(w["words"])]
    assert min(drop) >= 8, drop


@pytest.mark.parametrize("name,target", [("horror_rain", -16), ("horror_rain_shorts", -14)])
def test_loudness_and_true_peak(demo_lib, tmp_path, name, target):               # criteria 4, 9
    v = make_voice(tmp_path / "v.wav", BURSTS, 10, sr=44100)
    cues = [{"index": 1, "kind": "sfx", "args": "hit"}, {"index": 0, "kind": "sfx", "args": "door_creak @0.3"}]
    r = mix(v, words_for(BURSTS, cues), name, out=tmp_path / "o.wav", library=demo_lib)
    assert abs(r.integrated_lufs - target) <= 1.0, r.integrated_lufs
    assert r.true_peak_db <= -1.0, r.true_peak_db
    assert load_recipe(name).loudness.target_lufs == target
    assert (tmp_path / "o.attribution.txt").read_text().count("cc0") >= 2


def test_two_pass_changes_gain_not_just_limiter(noise_lib, tmp_path):
    v = make_voice(tmp_path / "v.wav", BURSTS, 10, amp=0.02)                     # quiet voice -> big gain
    r = mix(v, words_for(BURSTS), bed_recipe(loudness={"target_lufs": -16}), out=tmp_path / "o.wav",
            library=noise_lib.root)
    assert abs(r.integrated_lufs + 16) <= 1.0 and r.true_peak_db <= -1.0
    assert r.norm_mode != "limiter-only"


def test_seamless_loop_no_click(lib, tmp_path):                                  # criterion 7 (non-loopable bed)
    add(lib, make_sine(tmp_path / "s.wav", 310.7, 3.0), "bed", loopable=False)  # 0.1 cycle mismatch at a hard cut
    v = make_silence(tmp_path / "v.wav", 9)
    r = mix(v, None, bed_recipe(bed="beds/s.wav", loop_crossfade_s=0.5, duck=None), out=tmp_path / "o.wav",
            library=lib.root, work_dir=tmp_path / "wd")
    x = A.read_pcm(r.out, sr=48000)
    ref = A.max_step(x, 0.3, 2.0, 48000)
    for seam in (2.5, 5.0, 7.5):                                                 # unit = 3.0 - 0.5
        assert A.max_step(x, seam - 0.02, seam + 0.02, 48000) <= ref * 1.25
    # sanity: a hard cut of this sine really would click (guards the test itself)
    import math
    jump = abs(math.sin(2 * math.pi * 310.7 * 3.0) - math.sin(0.0))
    assert jump > 0.5
    assert len(list((tmp_path / "wd").glob("unit_*.wav"))) == 1                  # looped once, reused


def test_loopable_flag_uses_plain_loop(lib, tmp_path):
    add(lib, make_sine(tmp_path / "s.wav", 300, 3.0), "bed", loopable=True)    # 900 whole cycles
    v = make_silence(tmp_path / "v.wav", 8)
    r = mix(v, None, bed_recipe(bed="beds/s.wav", duck=None), out=tmp_path / "o.wav", library=lib.root)
    x = A.read_pcm(r.out, sr=48000)
    assert A.max_step(x, 2.98, 3.02, 48000) <= A.max_step(x, 0.3, 2.0, 48000) * 1.25
    assert abs(r.duration_s - 8) < 0.05


def test_dry_run_and_atomic_failure(noise_lib, tmp_path, monkeypatch):           # criterion 10
    v = make_voice(tmp_path / "v.wav", BURSTS, 10)
    out = tmp_path / "o.wav"
    r = mix(v, words_for(BURSTS), bed_recipe(), out=out, library=noise_lib.root, dry_run=True)
    assert r.dry_run and not out.exists() and not list(tmp_path.glob("*.attribution.txt"))
    assert "sidechaincompress" in r.graph and r.ffmpeg_cmd[0].endswith("ffmpeg")

    import monovid_audio.mixer as M

    def boom(premix, dest, out_, rec, warnings):
        Path(dest).write_bytes(b"partial")
        raise FFmpegError("boom")

    monkeypatch.setattr(M, "_normalize", boom)
    with pytest.raises(FFmpegError):
        mix(v, words_for(BURSTS), bed_recipe(), out=out, library=noise_lib.root)
    assert not out.exists() and not [p for p in tmp_path.iterdir() if ".part" in p.name]


def test_ffmpeg_error_carries_stderr(tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_text("not audio")
    with pytest.raises(FFmpegError) as ei:
        mix(bad, None, "none", out=tmp_path / "o.wav")
    assert ei.value.stderr_tail


@pytest.mark.parametrize("sr,ch", [(44100, 1), (48000, 2), (22050, 1)])
def test_voice_formats(tmp_path, sr, ch):                                        # criterion 11
    v = make_voice(tmp_path / "v.wav", BURSTS, 9, sr=sr, ch=ch)
    r = mix(v, {"words": [], "meta": {}}, "none", out=tmp_path / "o.wav")      # zero cues, zero words
    assert abs(r.duration_s - 9) < 0.05
    left = A.rms_db(A.read_pcm(r.out, 16000, af="pan=mono|c0=c0"))
    right = A.rms_db(A.read_pcm(r.out, 16000, af="pan=mono|c0=c1"))
    if ch == 1:
        assert abs(left - right) < 0.1                     # mono duplicated to both channels


def test_zero_length_voice(demo_lib, tmp_path):                                  # criterion 11
    v = make_silence(tmp_path / "v.wav", 0)
    r = mix(v, None, "horror_rain", out=tmp_path / "o.wav", library=demo_lib)
    assert (tmp_path / "o.wav").exists() and r.duration_s < 0.05
    assert any("zero duration" in w for w in r.warnings)


def test_offline(demo_lib, tmp_path, monkeypatch):                               # criterion 9
    def deny(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    v = make_voice(tmp_path / "v.wav", BURSTS, 6)
    r = mix(v, words_for(BURSTS), "calm_room", out=tmp_path / "o.wav", library=demo_lib)
    assert r.true_peak_db <= -1.0


def test_arrange_backend_is_optional(tmp_path):
    from monovid_audio import BackendError
    v = make_voice(tmp_path / "v.wav", BURSTS, 3)
    with pytest.raises(BackendError):
        mix(v, None, "none", out=tmp_path / "o.wav", backend="arrange")

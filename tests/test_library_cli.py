from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import make_noise, make_silence, make_voice, words_for
from monovid_audio import Library, LicenseError, mix
from monovid_audio.cli import main
from monovid_audio.doctor import run_doctor

pytestmark = pytest.mark.ffmpeg


def test_add_refuses_missing_or_bad_license(lib: Library, tmp_path):             # criterion 8
    f = make_noise(tmp_path / "n.wav", 2)
    with pytest.raises(LicenseError):
        lib.add(f, "bed", None, "https://x")
    with pytest.raises(LicenseError, match="not accepted"):
        lib.add(f, "bed", "cc-by-nc", "https://x")
    with pytest.raises(LicenseError, match="source"):
        lib.add(f, "bed", "cc0", "")
    assert lib.assets() == []


def test_add_measures_hashes_and_is_idempotent(lib: Library, tmp_path):
    f = make_noise(tmp_path / "n.wav", 2)
    a = lib.add(f, "bed", "commercial-ok", "https://x", "me", True)
    b = lib.add(f, "bed", "commercial-ok", "https://x")
    assert a == b and len(lib.assets()) == 1 and (lib.root / a.file).is_file()
    assert a.loopable and abs(a.duration_s - 2) < 0.05 and a.lufs < 0 and len(a.sha256) == 64


def test_unindexed_asset_is_refused_at_mix_time(lib: Library, tmp_path):
    (lib.root / "beds").mkdir(parents=True)
    make_noise(lib.root / "beds" / "raw.wav", 3)
    v = make_silence(tmp_path / "v.wav", 3)
    with pytest.raises(LicenseError, match="not in the asset index"):
        mix(v, None, {"bed": "beds/raw.wav"}, out=tmp_path / "o.wav", library=lib.root)
    r = mix(v, None, {"bed": "beds/raw.wav"}, out=tmp_path / "o.wav", library=lib.root, strict_license=False)
    assert r.attribution[0]["license"] == "unknown" and r.warnings


def test_attribution_file_content(lib: Library, tmp_path):
    f = make_noise(tmp_path / "n.wav", 3)
    lib.add(f, "bed", "commercial-ok", "https://example.org/rain", "Jane Foley")
    v = make_voice(tmp_path / "v.wav", [(0.5, 2.5)], 3)
    r = mix(v, None, {"bed": "beds/n.wav", "duck": None}, out=tmp_path / "o.wav", library=lib.root)
    txt = r.attribution_file.read_text()
    assert "Jane Foley" in txt and "https://example.org/rain" in txt and "commercial-ok" in txt
    r2 = mix(v, None, "none", out=tmp_path / "p.wav")
    assert "No third-party audio" in r2.attribution_file.read_text()


def test_doctor_detects_problems(lib: Library, tmp_path):
    f = make_noise(tmp_path / "n.wav", 2)
    e = lib.add(f, "bed", "cc0", "https://x")
    assert not [c for c in run_doctor(lib.root) if c.status == "FAIL"]
    (lib.root / e.file).write_bytes(b"changed")
    assert any(c.status == "WARN" and "hash" in c.name for c in run_doctor(lib.root))
    (lib.root / e.file).unlink()
    assert any(c.status == "FAIL" and "missing" in c.detail for c in run_doctor(lib.root))
    raw = lib.raw_index()
    raw[0]["license"] = ""
    lib.index_path.write_text(__import__("yaml").safe_dump(raw))
    assert any(c.status == "FAIL" and "license" in c.name for c in run_doctor(lib.root))


def test_cli_end_to_end(tmp_path: Path, monkeypatch, capsys):
    """The README quickstart, verbatim, against a fresh library."""
    monkeypatch.setenv("MONOVID_AUDIO_HOME", str(tmp_path / "home"))
    bursts = [(1.0, 3.0), (5.0, 8.0)]
    v = make_voice(tmp_path / "voice.wav", bursts, 10)
    cues = [{"index": 1, "kind": "sfx", "args": "door_creak @0.5"}]
    (tmp_path / "words.json").write_text(json.dumps(words_for(bursts, cues, 10)))
    assert main(["doctor"]) == 0
    assert main(["demo-assets"]) == 0
    assert main(["list", "--kind", "bed"]) == 0
    assert "rain_loop" in capsys.readouterr().out
    capsys.readouterr()
    assert main(["mix", str(v), "--words", str(tmp_path / "words.json"), "--recipe", "horror_rain",
                 "--out", str(tmp_path / "mixed.wav"), "--tail", "2", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert abs(rep["duration_s"] - 12) < 0.05 and rep["true_peak_db"] <= -1.0
    assert (tmp_path / "mixed.wav").exists() and (tmp_path / "mixed.attribution.txt").exists()
    assert main(["mix", str(v), "--recipe", "horror_rain", "--out", str(tmp_path / "d.wav"), "--dry-run"]) == 0
    assert not (tmp_path / "d.wav").exists()
    assert main(["add", str(make_noise(tmp_path / "x.wav", 2)), "--kind", "bed"]) == 2      # no license -> error exit
    assert main(["recipes"]) == 0

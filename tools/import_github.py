#!/usr/bin/env python3
"""Import CC0 sounds from two GitHub repos into the mvaudio library.
Needs internet on the first run only (downloads are cached in .cache/).
Edit MAP to swap a sound, then re-run:  python tools/import_github.py
"""
import hashlib, json, re, subprocess, sys, tempfile, urllib.request, zipfile
from pathlib import Path
from monovid_audio.library import Library

CACHE = Path(".cache")
REPOS = {"audioscape": "https://github.com/Joejibobo/audioscape-music",
         "mangarr": "https://github.com/Asion001/mangarr-sounds"}
# our sound name: (kind, repo, item)   AudioScape item = id; mangarr item = pack/file stem
MAP = {
    "rain_loop": ("bed", "audioscape", "fs200271-rain-light-1-rural"),
    "beds_rain_roof": ("bed", "audioscape", "fs672759-strong-rain-under-roof"),
    "wind": ("bed", "audioscape", "fs147512-wind-blowing-and-howling-in"),
    "fireplace": ("bed", "audioscape", "fs875072-fireplace"),
    "clock_room": ("bed", "audioscape", "fs371070-grandads-wall-clock-c1926"),
    "bed_dread_quiet": ("bed", "audioscape", "fs451170-room-tone-cellar-dead-quiet"),
    "crickets": ("bed", "mangarr", "nature/night-crickets-back-porch-333221"),
    "city_night": ("bed", "mangarr", "city/city-streets-by-night-ambient-atmosphere-270881"),
    "beds_heartbeat": ("bed", "audioscape", "heartbeat-loop"),
    "door_creak": ("stinger", "audioscape", "door-open-old"),
    "st_footsteps": ("stinger", "audioscape", "footsteps-wood"),
    "st_bell": ("stinger", "audioscape", "bell-church"),
    "chime": ("stinger", "audioscape", "bell-small"),
    "page_turn": ("stinger", "mangarr", "objects/page-turn-kenney"),
    "st_creak": ("stinger", "mangarr", "objects/creak-kenney"),
    "thunder": ("stinger", "audioscape", "thunder-short-mid"),
    "wolf_howl": ("stinger", "audioscape", "wolf-howl"),
    "scream": ("stinger", "audioscape", "scream-short"),
    "gunshot": ("stinger", "audioscape", "gunshot-woods"),
    "glass_break": ("stinger", "audioscape", "glass-break"),
    "door_knock": ("stinger", "audioscape", "door-knock-wood"),
    "owl_hoot": ("stinger", "mangarr", "nature/owl-hoot-465697"),
}
MAX_STINGER_S = 8

def download(url, dest, sha=None):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, part)
        part.replace(dest)
    if sha and hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
        dest.unlink()
        raise ValueError("checksum mismatch, run again")
    return dest

def audioscape(item):
    root = CACHE / "audioscape"
    fx = json.loads((root / "effects.json").read_text())
    for e in next(v for v in fx.values() if isinstance(v, list)):
        if e["id"] == item:
            f = download(fx["baseURL"] + e["file"], CACHE / "audio" / e["file"], e["sha256"])
            return f, e["licence"], e["source"]["url"], e["source"]["author"]
    data = json.loads((root / "ambience.json").read_text())
    for e in next(v for v in data.values() if isinstance(v, list)):
        if e["id"] == item:
            f = download(e["remote"]["url"], CACHE / "audio" / f"{item}.m4a", e["remote"]["sha256"])
            lic = e["licence"]
            return f, lic["licence"], lic["source"], lic["author"]
    raise KeyError("not in AudioScape catalog")

def mangarr(item):
    pack, stem = item.split("/")
    info = json.loads((CACHE / "mangarr" / "packs" / f"mangarr-{pack}" / "pack.json").read_text())
    t = next(t for t in info["tracks"] if Path(t["file"]).stem == stem)
    z = download(f"{REPOS['mangarr']}/releases/latest/download/mangarr-{pack}.zip",
                 CACHE / "audio" / f"mangarr-{pack}.zip")
    out = CACHE / "audio" / Path(t["file"]).name
    with zipfile.ZipFile(z) as zf:
        member = next(n for n in zf.namelist() if n.endswith(Path(t["file"]).name))
        out.write_bytes(zf.read(member))
    return out, t["license"], t["source_url"], t.get("attribution", "")

def convert(src, dest, kind):
    if kind == "bed":
        af, extra = "loudnorm=I=-23:TP=-3", []
    else:  # trim long effects and peak them at -3 dB
        r = subprocess.run(["ffmpeg", "-i", str(src), "-t", str(MAX_STINGER_S), "-af", "volumedetect",
                            "-f", "null", "-"], capture_output=True, text=True, check=True)
        peak = float(re.search(r"max_volume: (-?[\d.]+) dB", r.stderr)[1])
        af, extra = f"volume={-3 - peak}dB", ["-t", str(MAX_STINGER_S)]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), *extra, "-af", af,
                    "-ar", "48000", "-ac", "2", str(dest)], check=True)

def main():
    for name, url in REPOS.items():
        if not (CACHE / name).exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", url, str(CACHE / name)], check=True)
    lib, failed = Library(), []
    for name, (kind, repo, item) in MAP.items():
        try:
            src, lic, url, author = (audioscape if repo == "audioscape" else mangarr)(item)
            if not lic.startswith("CC0"):
                raise ValueError(f"licence is {lic}, not CC0")
            with tempfile.TemporaryDirectory() as td:
                wav = Path(td) / f"{name}.wav"
                convert(src, wav, kind)
                rel = f"{kind}s/{name}.wav"
                lib._write([a for a in lib.assets() if a.file != rel])
                (lib.root / rel).unlink(missing_ok=True)
                lib.add(wav, kind, "cc0", url, author)
            print("OK  ", name)
        except Exception as e:
            failed.append(name)
            print(f"FAIL {name}: {e}")
    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()

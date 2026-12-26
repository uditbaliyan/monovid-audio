#!/usr/bin/env python3
"""Offline import of CC0 recordings you downloaded from Freesound.
Put each file, keeping its original name, in a folder named after the sound it replaces:
  incoming/siren/12345__username__some-title.wav
Then run:  python tools/import_local.py
"""
import re, subprocess, tempfile
from pathlib import Path
from monovid_audio.library import Library

def main():
    lib = Library()
    for d in sorted(p for p in Path("incoming").glob("*") if p.is_dir()):
        name = d.name
        old = [a for a in lib.assets() if Path(a.file).stem == name]
        files = [f for f in d.iterdir() if not f.name.startswith(".")]
        m = re.match(r"(\d+)__(.+?)__", files[0].name) if len(files) == 1 else None
        if not old or not m:
            print(f"SKIP {name}: " + ("unknown sound name" if not old else "needs exactly one file with its Freesound name"))
            continue
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / f"{name}.wav"
            if subprocess.run(["ffmpeg", "-v", "error", "-i", str(files[0]), "-ar", "48000", "-ac", "2", str(wav)]).returncode:
                print(f"SKIP {name}: ffmpeg cannot read it"); continue
            lib._write([a for a in lib.assets() if a.file != old[0].file])
            (lib.root / old[0].file).unlink(missing_ok=True)
            lib.add(wav, old[0].kind, "cc0", f"https://freesound.org/s/{m[1]}/", m[2])
            print(f"OK   {name}")

if __name__ == "__main__":
    main()

# Story asset pack

    pip install . numpy
    python tools/make_assets.py
    mvaudio mix voice.wav --words words.json --recipe bedtime --out out.wav

Recipes: bedtime, crime, mystery, supernatural, horror_story (and built-in nightmare).
Cues: `<<sfx name>>` and `<<bed name>>`, using the names listed in the recipe.
All sounds are synthesized by the script (CC0). Run commands from the repo root.

## Real recordings (offline import)

Download CC0 files from Freesound once, keep their names, put each in `incoming/<sound_name>/`,
then run `python tools/import_local.py`. Running make_assets.py again overwrites them.

## GitHub sounds (AudioScape and mangarr-sounds)

    python tools/make_assets.py     # synthetic placeholders for everything
    python tools/import_github.py   # replaces many of them with CC0 recordings

The first run downloads; later runs use .cache/. Re-run both in this order.

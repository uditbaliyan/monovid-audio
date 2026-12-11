# monovid+ hook (optional)

1. `pip install monovid-audio` (same environment as monovid+), then `mvaudio demo-assets` (or `mvaudio add ...` your own CC0 / commercial-ok audio).
2. In your monovid+ checkout: `git apply /path/to/integration/monovid_plus_audio_hook.patch` (touches only `src/monovid_plus/cli.py`; generated against monovid `8e288c0`).
3. Add to a style YAML: `audio: {recipe: horror_rain}` (use `horror_rain_shorts`, -14 LUFS, for Shorts styles).
4. `mvp build script.txt out.mp4 --style horror` now mixes after alignment (and after `--tighten`) and renders with `out_mixed.wav`.
5. `mvp shorts script.txt voice.wav` (native mode) mixes the FULL narration once; the existing `-ss/-t` clip cutting then works on the mixed file.
6. No `audio:` block: behavior is unchanged. Block present but monovid-audio missing: ONE warning, dry narration used.
7. Cues come from `words.json["meta"]["cues"]`; use `<<sfx name @0.5>>` and `<<bed name>>` in the script.
8. Attribution lands beside the mix as `out_mixed.attribution.txt`; paste it into the description if any asset needs credit.

# monovid-audio

Mix narration with a looping ambient bed, voice-triggered ducking, stingers and two-pass loudness normalization. Needs only `ffmpeg`/`ffprobe` (>= 4.4) and `PyYAML`. Fully offline, zero cost, usable by any video tool (monovid+ hook in `integration/`).

## Quickstart
```bash
pip install .                 # needs ffmpeg on PATH
mvaudio doctor
mvaudio demo-assets           # synthesizes CC0 beds + stingers into ~/.monovid/audio
mvaudio mix voice.wav --words words.json --recipe horror_rain --out mixed.wav [--tail 2] [--dry-run] [--json]
```
Python:
```python
from monovid_audio import mix, Cue
r = mix("voice.wav", words="words.json", recipe="horror_rain", out="mixed.wav")
print(r.integrated_lufs, r.true_peak_db, r.bed_reduction_db, r.warnings)
```
Outputs `mixed.wav` (48 kHz stereo, 24-bit) and `mixed.attribution.txt`.

## Recipes
Search order: explicit path, `./recipes/`, `~/.monovid/audio/recipes/`, built-ins (`horror_rain` -16 LUFS, `horror_rain_shorts` -14, `calm_room`, `none` = loudness only). `extends:` another recipe. Unknown keys raise `RecipeError` with a did-you-mean.

### Cinematic horror options
- `voice: horror | clean` (or a mapping: `highpass_hz, warmth_db, mud_cut_db, presence_db, deess, compress_ratio, reverb_db, reverb_s`): EQ, de-esser, compressor and a short dark reverb on the narration, applied before ducking. The reverb impulse response is synthesized by ffmpeg, so no extra files are needed. `reverb_db` is the wet level relative to the dry voice.
- `room_tone: auto | <library ref>` and `room_tone_gain_db` (default -34): a quiet tone that runs under the whole mix, is never ducked and is not switched by `bed` cues, so gaps between sentences are never digital silence. `auto` synthesizes one with ffmpeg; use a real recording for the best result.
- `scare: {riser, gap_s, dip_db, layers}` + the `scare` cue kind: `Cue("scare", "hit", time=49.7)` places the riser so it ends `gap_s` before the hit, dips the bed (not the room tone) to `dip_db` for the gap, then fires the hit plus any `layers` at the cue time. Leave the narration silent during the gap. `dip_in_s` / `dip_out_s` ease the bed down and let it bloom back after the hit.
- `stinger_fade_in_s`, `stinger_fade_out_s`, `stinger_lead_s` (all default 0 = as recorded) make every effect ease in and out; the lead starts it early so its body lands on the cue. `stinger_overrides: {name: {fade_in_s, fade_out_s, lead_s, gain_db, pan}}` tunes single sounds (a hit usually wants a shorter fade-in). `bed_crossfade_s` slows `bed` switches.
- `scatter: [{sfx: name | [names], every_s: [lo, hi], gain_db: [lo, hi], pan: [lo, hi], start_s, end_s, avoid_speech, seed, max_count}]` drops seeded random one-shots (a creak, a drip) into the gaps between sentences, each with its own gain and pan, so the ambience never sounds looped.
- `layers: [{file, gain_db, start_s, end_s, fade_s}]` run extra loops together with the bed (drone + wind + rain), relative to the bed's level, ducked with it, easing in and out. Requires a bed.
```yaml
name: horror_rain
bed: beds/rain_loop.wav            # library-relative or absolute (null = no bed)
beds: {wind: beds/wind.wav}        # optional names for <<bed wind>>
bed_gain_db: -14
duck: {threshold: 0.02, ratio: 10, attack_ms: 20, release_ms: 500}   # null disables
loop_crossfade_s: 2.0              # seamless loop when the bed is shorter than the voice (unless loopable: true)
fade_in_s: 1.5
fade_out_s: 3.0
tail_s: 0.0                        # extra bed after the voice
stingers: {door_creak: stingers/door_creak.wav, hit: stingers/low_hit.wav}
stinger_gain_db: -6
loudness: {target_lufs: -16, true_peak_db: -1.5, lra: 11}
```

## Cues
From `words.json["meta"]["cues"]` (index = next spoken word; `index == len(words)` = end of voice) or `cues=[Cue(kind, args, time=None, word_index=None)]`. Only `sfx` and `bed` are used; other kinds are ignored.
- `<<sfx name>>` fires at that word's start; `<<sfx name @0.5>>` adds an offset (negative allowed, placement clamped to `[0, voice_duration]`). Stingers are never ducked.
- `<<bed name>>` switches the bed with a 1.5 s crossfade centred on the word start.

## License policy
The library refuses any asset without a license, a `--source` URL, or with anything other than `cc0` / `commercial-ok`. `mvaudio add file.wav --kind bed --license cc0 --source URL [--author X] [--loopable]` copies, measures LUFS, hashes (idempotent on sha256) and indexes it. Mixing with a file that is not indexed raises `LicenseError` (`--allow-unlicensed` to override). No third-party audio is bundled; `demo-assets` synthesizes its own. You are responsible for the provenance of what you add.

## Commands
`mix`, `add`, `list [--kind]`, `recipes`, `demo-assets`, `doctor` (PASS/WARN/FAIL, exit 1 on FAIL). Optional extras: `[numpy]`, `[arrange]`, `[dev]`.

## Troubleshooting
- `FFmpegError ... lacks required filters`: install a full ffmpeg build >= 4.4.
- `MissingAssetError`: it lists the recipe field and every path searched; run `mvaudio demo-assets` or `mvaudio add`.
- "bed is only ducked by X dB": `duck.threshold` is an absolute level; lower it or raise `ratio` for quiet voices.
- Loudness warnings: very peaky or very short material may not reach the target under the true-peak ceiling.
- Debug: `mvaudio -v mix ...`, `--dry-run` prints the exact graph, `--work-dir` keeps the premix and loop units.

## Known risks
- `audio-arrange` is young (v0.1.0, one maintainer, Beta); kept optional, and the adapter is a stub.
- Not yet validated with a real field-recorded rain bed or real speech; tests use synthesized audio (including a deliberately mismatched loop and click stingers through `adelay`+`amix`).
- Platform loudness targets change; they live in the recipe (-16 default, -14 Shorts).
- `-filter_complex_script` is deprecated in ffmpeg 7+.

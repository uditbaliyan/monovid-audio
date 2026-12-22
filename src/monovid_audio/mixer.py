"""The mixing engine: bed (loop / switch / duck), stingers, two-pass loudness, atomic output."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import tempfile
import uuid
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import analysis, ff
from .cues import Cue, ResolvedCue, cues_from_words, load_words, resolve_cues
from .errors import LicenseError, MissingAssetError, MonovidAudioError
from .library import Asset, Library, check_license
from .locking import file_lock
from .recipe import Recipe, Voice, load_recipe

log = logging.getLogger(__name__)
SR = 48000
SCRIPT_THRESHOLD = 6000      # graph chars before switching to -filter_complex_script
STEREO = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"


@dataclass
class MixReport:
    out: Path
    duration_s: float
    voice_duration_s: float
    integrated_lufs: float
    true_peak_db: float
    lra: float
    bed_reduction_db: float | None
    stingers: list[dict[str, Any]]
    beds: list[dict[str, Any]]
    warnings: list[str]
    attribution: list[dict[str, Any]]
    ffmpeg_cmd: list[str]
    # extras (not part of the minimal contract)
    voice_delta_db: float | None = None
    norm_mode: str = ""
    graph: str = ""
    commands: list[list[str]] = field(default_factory=list)
    premix: Path | None = None
    attribution_file: Path | None = None
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        def conv(v: Any) -> Any:
            return str(v) if isinstance(v, Path) else v
        return json.loads(json.dumps({k: conv(v) for k, v in asdict(self).items()}, default=str))


@dataclass
class _Seg:
    name: str
    start: float
    path: Path
    asset: Asset | None
    unit: Path = Path()
    length: float = 0.0


@dataclass
class _Sting:
    name: str
    requested: float
    placed: float
    path: Path
    asset: Asset | None
    dur: float
    fade_in: float = 0.0
    fade_out: float = 0.0
    gain_db: float = 0.0
    pan: float = 0.0


# --------------------------------------------------------------------------- planning
def _lookup(lib: Library, path: Path, strict: bool, warnings: list[str], what: str) -> Asset | None:
    asset = lib.find(path)
    if asset is None:
        msg = f"{what} {path} is not in the asset index, or changed since it was added (no license on record)"
        if strict:
            raise LicenseError(msg + "; register it with `mvaudio add` (cc0 | commercial-ok)")
        warnings.append(msg + "; attribution lists it as unlicensed")
        return None
    check_license(asset.license, str(path))
    return asset


def _plan_beds(rec: Recipe, cues: list[ResolvedCue], total: float, warnings: list[str]) -> list[tuple[str, str, float]]:
    """Return [(name, ref, start_s)] with a spec-compliant crossfade layout."""
    raw: list[tuple[str, str, float]] = []
    if rec.bed:
        raw.append((Path(rec.bed).stem, rec.bed, 0.0))
    for c in cues:
        if c.kind != "bed":
            continue
        ref = rec.beds.get(c.name, c.name)
        if not raw:
            raw.append((c.name, ref, 0.0))
        elif raw[-1][0] != c.name:
            raw.append((c.name, ref, max(c.requested_s, 0.0)))
    x = rec.bed_crossfade_s
    out: list[tuple[str, str, float]] = raw[:1]
    for name, ref, t in raw[1:]:
        t2 = max(t, out[-1][2] + x if len(out) > 1 else x / 2)
        if t2 > total - x / 2:
            warnings.append(f"bed cue {name!r} at {t:.2f}s dropped: no room for a {x}s crossfade before the end")
            continue
        if abs(t2 - t) > 1e-6:
            warnings.append(f"bed cue {name!r} moved from {t:.2f}s to {t2:.2f}s to fit the {x}s crossfade")
        out.append((name, ref, t2))
    return out


def _unit(src: Path, asset: Asset | None, need: float, rec: Recipe, wd: Path,
          warnings: list[str]) -> tuple[Path, list[str] | None]:
    """A 48k stereo float 'unit' that loops seamlessly. Returns (path, command-or-None-if-cached)."""
    pr = ff.probe(src)
    if pr.duration <= 0.01:
        raise MonovidAudioError(f"bed {src} contains no audio")
    loopable = bool(asset and asset.loopable)
    st = src.stat()
    xf = min(rec.loop_crossfade_s, pr.duration / 3)
    need_loop = not loopable and pr.duration < need
    key = hashlib.sha1(f"{src.resolve()}|{st.st_mtime_ns}|{st.st_size}|{loopable}|{xf:.3f}|{need_loop}".encode()).hexdigest()[:12]
    unit = wd / f"unit_{key}.wav"
    if need_loop and xf > 0.01:
        # two separate inputs: an asplit feeding both acrossfade pads deadlocks and yields an empty file
        graph = (f"[0:a]{STEREO},atrim=start={xf:.6f},asetpts=PTS-STARTPTS[m];"
                 f"[1:a]{STEREO},atrim=duration={xf:.6f},asetpts=PTS-STARTPTS[h];"
                 f"[m][h]acrossfade=d={xf:.6f}:c1=qsin:c2=qsin[u]")
        cmd = [*ff.base_cmd(), "-i", str(src), "-i", str(src), "-filter_complex", graph, "-map", "[u]",
               "-c:a", "pcm_f32le", str(unit)]
    else:
        if need_loop:
            warnings.append(f"bed {src.name} is too short to crossfade-loop; looping with a hard cut")
        cmd = [*ff.base_cmd(), "-i", str(src), "-af", STEREO, "-c:a", "pcm_f32le", str(unit)]
    return unit, (None if unit.is_file() else cmd)


def _layout(segs: list[_Seg], total: float, x: float) -> None:
    n = len(segs)
    for k, s in enumerate(segs):
        lo = s.start - (x / 2 if k > 0 else 0.0)
        hi = (segs[k + 1].start + x / 2) if k + 1 < n else total
        s.length = max(hi - lo, 0.001)


def _voice_conv(channels: int) -> str:
    if channels == 1:
        return "aresample=48000,pan=stereo|c0=c0|c1=c0,aformat=sample_fmts=fltp"
    return STEREO


def _voice_chain(v: Voice, ir_idx: int | None) -> tuple[list[str], str]:
    """Filtergraph lines turning [vc0] into [vc]; returns (lines, label of the final voice)."""
    f = [f"highpass=f={v.highpass_hz:g}",
         f"equalizer=f=140:t=q:w=1:g={v.warmth_db:g}",
         f"equalizer=f=320:t=q:w=1.2:g={v.mud_cut_db:g}",
         f"equalizer=f=3000:t=q:w=1:g={v.presence_db:g}"]
    if v.deess > 0:
        f.append(f"deesser=i={v.deess:g}:m=0.5:f=0.5")
    if v.compress_ratio > 1:
        f.append(f"acompressor=threshold=-22dB:ratio={v.compress_ratio:g}:attack=8:release=160:makeup=4")
    if ir_idx is None:
        return [f"[vc0]{','.join(f)},alimiter=limit=0.89:level=disabled[vc]"], "[vc]"
    return [f"[vc0]{','.join(f)},asplit=2[vd][vw]",
            # afir's `dry` is the INPUT gain (0 would silence the wet path). gtype=ac leaves the wet ~12 dB below the
            # dry for speech, so +12 makes reverb_db read as "wet level relative to dry".
            f"[vw][{ir_idx}:a]afir=dry=1:wet=1:gtype=ac,volume={v.reverb_db + 12:g}dB[vwet]",
            "[vd][vwet]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.89:level=disabled[vc]"], "[vc]"


def _ir_cmd(v: Voice, dest: Path) -> list[str]:
    """Synthesize a dark stereo reverb impulse response with ffmpeg only (decorrelated, low-passed, decaying noise)."""
    d = f"{v.reverb_s:.3f}"
    side = lambda seed: (f"anoisesrc=d={d}:c=white:r={SR}:seed={seed},lowpass=f=2200,"        # noqa: E731
                         f"afade=t=in:st=0:d=0.02,afade=t=out:st=0:d={d}:curve=exp")
    return [*ff.base_cmd(), "-f", "lavfi", "-i", side(11), "-f", "lavfi", "-i", side(12), "-filter_complex",
            "[0:a][1:a]amerge=inputs=2,volume=4dB[o]", "-map", "[o]", "-c:a", "pcm_f32le", str(dest)]


def _graph(rec: Recipe, channels: int, segs: list[_Seg], stings: list[_Sting], total: float,
           analysis_mode: bool = False, ir: bool = False, room: bool = False,
           dips: list[tuple[float, float]] | None = None, n_layers: int = 0) -> str:
    L: list[str] = []
    has_bed = bool(segs)
    vsrc = "[v]"
    if rec.voice:
        L.append(f"[0:a]{_voice_conv(channels)}[vc0]")
        lines, vsrc = _voice_chain(rec.voice, (1 + len(segs) + len(stings)) if ir else None)
        L.extend(lines)
        L.append(f"{vsrc}anull[v0]")
    else:
        L.append(f"[0:a]{_voice_conv(channels)}[v0]")
    L.append("[v0]asplit=2[v][sc]" if has_bed else "[v0]anull[v]")
    labels = ["[v]"]
    if has_bed:
        for k, s in enumerate(segs):
            L.append(f"[{1 + k}:a]atrim=duration={s.length:.6f},asetpts=PTS-STARTPTS[s{k}]")
        cur = "[s0]"
        for k in range(1, len(segs)):
            nxt = f"[j{k}]"
            L.append(f"{cur}[s{k}]acrossfade=d={rec.bed_crossfade_s}:c1=tri:c2=tri{nxt}")
            cur = nxt
        if n_layers and not analysis_mode:
            lbase = 1 + len(segs) + len(stings) + (1 if ir else 0) + (1 if room else 0)
            names = []
            for k, ly in enumerate(rec.layers[:n_layers]):
                fx = [f"atrim=duration={total:.6f}", "asetpts=PTS-STARTPTS", f"volume={ly.gain_db:g}dB"]
                if ly.fade_s > 0:
                    fx.append(f"afade=t=in:st=0:d={ly.fade_s:g}:curve=qsin")
                    end = min(ly.end_s if ly.end_s is not None else total, total)
                    fx.append(f"afade=t=out:st={max(end - ly.start_s - ly.fade_s, 0):.4f}:d={ly.fade_s:g}:curve=qsin")
                if ly.end_s is not None:
                    fx.append(f"atrim=duration={max(ly.end_s - ly.start_s, 0.01):.4f}")
                if ly.start_s > 0:
                    ms = round(ly.start_s * 1000)
                    fx.append(f"adelay={ms}|{ms}")
                L.append(f"[{lbase + k}:a]{','.join(fx)}[ly{k}]")
                names.append(f"[ly{k}]")
            L.append(f"{cur}{''.join(names)}amix=inputs={1 + len(names)}:duration=first:dropout_transition=0:normalize=0[bgm]")
            cur = "[bgm]"
        chain = [f"volume={rec.bed_gain_db}dB"]
        floor = 10 ** (rec.scare.dip_db / 20)
        di, do = rec.scare.dip_in_s, rec.scare.dip_out_s
        for a, b in dips or []:       # ease down into the gap, then bloom back after the hit (no snap)
            chain.append(f"volume='1-{1 - floor:.5f}*if(lt(t,{b:.4f}),clip((t-{a:.4f})/{di:g},0,1),clip(1-(t-{b:.4f})/{do:g},0,1))'"
                         ":eval=frame")
        if rec.fade_in_s > 0:
            chain.append(f"afade=t=in:st=0:d={rec.fade_in_s}")
        if rec.fade_out_s > 0:
            chain.append(f"afade=t=out:st={max(total - rec.fade_out_s, 0):.6f}:d={min(rec.fade_out_s, total):.6f}")
        chain.append(f"atrim=duration={total:.6f}")
        L.append(f"{cur}{','.join(chain)}[bg]")
        src = "[bg]"
        if analysis_mode:
            L.append("[bg]asplit=2[braw][bdin]")
            src = "[bdin]"
        if rec.duck:
            d = rec.duck
            L.append(f"[sc]apad=whole_dur={total:.6f}[scp]")
            L.append(f"{src}[scp]sidechaincompress=threshold={d.threshold}:ratio={d.ratio}:"
                     f"attack={d.attack_ms}:release={d.release_ms}[bd]")
        else:
            L.append(f"{src}anull[bd]")
            L.append("[sc]anullsink")
        labels.append("[bd]")
        if analysis_mode:
            L.append("[v]anullsink")
            return ";".join(L)
    base = 1 + len(segs)
    for n, st in enumerate(stings):
        ms = round(st.placed * 1000)
        fx = [STEREO, f"volume={rec.stinger_gain_db + st.gain_db:g}dB"]
        if st.fade_in > 0:
            fx.append(f"afade=t=in:st=0:d={st.fade_in:.4f}:curve=qsin")
        if st.fade_out > 0:
            fx.append(f"afade=t=out:st={max(st.dur - st.fade_out, 0):.4f}:d={min(st.fade_out, st.dur):.4f}:curve=qsin")
        if st.pan:
            ang = (st.pan + 1) * math.pi / 4          # equal-power pan law
            fx.append(f"pan=stereo|c0={math.cos(ang):.4f}*c0|c1={math.sin(ang):.4f}*c1")
        L.append(f"[{base + n}:a]{','.join(fx)},adelay={ms}|{ms}[st{n}]")
        labels.append(f"[st{n}]")
    if room:
        ridx = 1 + len(segs) + len(stings) + (1 if ir else 0)
        fo = min(rec.fade_out_s, total)
        L.append(f"[{ridx}:a]atrim=duration={total:.6f},asetpts=PTS-STARTPTS,volume={rec.room_tone_gain_db}dB,"
                 f"afade=t=in:st=0:d=0.5,afade=t=out:st={max(total - fo, 0):.6f}:d={fo:.6f}[rt]")
        labels.append("[rt]")
    if len(labels) > 1:
        L.append(f"{''.join(labels)}amix=inputs={len(labels)}:duration=longest:dropout_transition=0:normalize=0[m0]")
    else:
        L.append("[v]anull[m0]")
    L.append(f"[m0]apad=whole_dur={total:.6f}[m]" if (has_bed or rec.tail_s > 0 or room) else "[m0]anull[m]")
    return ";".join(L)


def _room_cmd(dest: Path) -> list[str]:
    """Synthesize a 24 s room tone with ffmpeg only: sub-bass brown noise + a faint mid 'air' band, slowly breathing."""
    g = (f"anoisesrc=d=24:c=brown:r={SR}:seed=5:a=0.9,lowpass=f=320[lo];"
         f"anoisesrc=d=24:c=pink:r={SR}:seed=6:a=0.5,bandpass=f=900:width_type=h:w=1200,tremolo=f=0.11:d=0.5,volume=-14dB[hi];"
         "[lo][hi]amix=inputs=2:normalize=0,aformat=channel_layouts=stereo[o]")
    return [*ff.base_cmd(), "-filter_complex", g, "-map", "[o]", "-c:a", "pcm_f32le", str(dest)]


def _inputs(voice: Path, segs: list[_Seg], stings: list[_Sting], ir: Path | None = None,
            room: Path | None = None, layers: list[Path] | None = None) -> list[str]:
    a = ["-i", str(voice)]
    for s in segs:
        a += ["-stream_loop", "-1", "-i", str(s.unit)]
    for st in stings:
        a += ["-i", str(st.path)]
    if ir is not None:
        a += ["-i", str(ir)]
    if room is not None:
        a += ["-stream_loop", "-1", "-i", str(room)]
    for lp in layers or []:
        a += ["-stream_loop", "-1", "-i", str(lp)]
    return a


def _filter_args(graph: str, wd: Path, name: str) -> list[str]:
    if len(graph) <= SCRIPT_THRESHOLD:
        return ["-filter_complex", graph]
    script = wd / name
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(graph, encoding="utf-8")
    v = ff.version()
    flag = "-filter_complex_script" if v is not None and v < (7,) else "-/filter_complex"
    return [flag, str(script)]


def _scatter_events(rule: Any, k: int, speech: list[tuple[float, float]], total: float) -> list[tuple[float, str, float, float]]:
    """Seeded, reproducible random placements: (time, stinger name, extra gain dB, pan). Never inside speech."""
    rng = random.Random(f"{rule.seed}:{k}")
    end = total if rule.end_s is None else min(rule.end_s, total)
    margin = 0.4
    out: list[tuple[float, str, float, float]] = []
    t = rule.start_s
    while len(out) < rule.max_count:
        t += rng.uniform(*rule.every_s)
        if rule.avoid_speech:
            for a, b in speech:                           # push past any speech window we landed in (or too close to)
                if a - margin <= t <= b + margin:
                    t = b + margin + rng.uniform(0.0, 0.8)
        if t >= end - 1.0:
            break
        out.append((round(t, 3), rng.choice(rule.sfx), rng.uniform(*rule.gain_db), rng.uniform(*rule.pan)))
    return out


# --------------------------------------------------------------------------- loudness
def _codec(out: Path) -> list[str]:
    ext = out.suffix.lower()
    if ext == ".flac":
        return ["-c:a", "flac", "-sample_fmt", "s32"]
    if ext in (".wav", ".wave", ""):
        return ["-c:a", "pcm_s24le"]
    return []


def _muxer(out: Path) -> list[str]:
    return [] if out.suffix else ["-f", "wav"]      # ffmpeg infers it from the suffix otherwise


def _lim(db: float) -> str:
    return f"alimiter=limit={min(1.0, max(0.0625, 10 ** (db / 20))):.5f}:level=disabled"


def _render(premix: Path, af: str, dest: Path, out: Path) -> None:
    ff.run([*ff.base_cmd(), "-i", str(premix), "-af", af, "-ar", str(SR), "-ac", "2", *_codec(out),
            *_muxer(out), str(dest)])


def _normalize(premix: Path, dest: Path, out: Path, rec: Recipe, warnings: list[str]) -> tuple[ff.Loudness, str]:
    tgt, tp = rec.loudness.target_lufs, rec.loudness.true_peak_db
    m1 = ff.measure(premix)
    if m1.silent:
        warnings.append("mix is silent; loudness normalization skipped")
        _render(premix, "anull", dest, out)
        return ff.measure(dest), "silent"
    if abs(m1.i - tgt) <= 0.5 and m1.tp <= tp:
        mode, af, gain = "limiter-only", _lim(tp), 0.0
    else:
        mode, gain = "loudnorm-2pass", tgt - m1.i
        af = (f"loudnorm=I={tgt}:TP={tp}:LRA={rec.loudness.lra}:measured_I={m1.i}:measured_LRA={m1.lra}:"
              f"measured_TP={m1.tp}:measured_thresh={m1.thresh}:offset={m1.offset}:linear=true:print_format=summary,"
              f"aresample={SR}")
    _render(premix, af, dest, out)
    fin = ff.measure(dest)
    for it in range(3):
        if abs(fin.i - tgt) <= 0.5 and fin.tp <= tp + 0.2:
            return fin, mode
        gain += tgt - fin.i if abs(fin.i - tgt) > 0.5 else 0.0
        mode = "gain+limiter"
        _render(premix, f"volume={gain:.3f}dB,{_lim(tp - 0.3 - 0.4 * it)}", dest, out)
        fin = ff.measure(dest)
    if abs(fin.i - tgt) > 1.0 or fin.tp > tp + 0.5:
        warnings.append(f"could not reach target: {fin.i:.1f} LUFS / {fin.tp:.1f} dBTP (target {tgt} / {tp})")
    return fin, mode


# --------------------------------------------------------------------------- analysis
def _bed_reduction(rec: Recipe, channels: int, voice: Path, segs: list[_Seg], total: float, wd: Path,
                   words: dict[str, Any] | None, warnings: list[str], ir: Path | None = None) -> float | None:
    if not segs or not rec.duck:
        return None
    graph = _graph(rec, channels, segs, [], total, analysis_mode=True, ir=ir is not None)
    raw, duck = wd / "bed_raw.wav", wd / "bed_duck.wav"
    tail = "aformat=channel_layouts=mono,aresample=16000"
    graph += f";[braw]{tail}[o1];[bd]{tail}[o2]"
    ff.run([*ff.base_cmd(), *_inputs(voice, segs, [], ir), *_filter_args(graph, wd, "graph_analysis.ffscript"),
            "-map", "[o1]", "-c:a", "pcm_f32le", str(raw), "-map", "[o2]", "-c:a", "pcm_f32le", str(duck)])
    wl = (words or {}).get("words") or []
    wins = analysis.voiced_windows(wl) if wl else analysis.detect_voiced(analysis.read_pcm(voice))
    if not wins:
        return None
    a, b = analysis.read_pcm(raw), analysis.read_pcm(duck)
    pa = pb = 0.0
    used = 0.0
    for s, e in wins:
        if used > 120:
            break
        pa += 10 ** (analysis.rms_db(a, s, e) / 10) * (e - s)
        pb += 10 ** (analysis.rms_db(b, s, e) / 10) * (e - s)
        used += e - s
    if pa <= 0 or pb <= 0:
        return None
    red = 10 * math.log10(pa / pb)
    if red < 8:
        warnings.append(f"bed is only ducked by {red:.1f} dB while the voice speaks (<8 dB); "
                        "lower duck.threshold or raise duck.ratio (threshold is absolute, voice may be quiet)")
    return round(red, 2)


def _voice_delta(voice: Path, premix: Path) -> float | None:
    left = "pan=mono|c0=c0"                # first channel only: ffmpeg's stereo->mono downmix adds +3 dB
    a = analysis.rms_db(analysis.read_pcm(voice, af=left))
    if a < -90:
        return None
    return round(analysis.rms_db(analysis.read_pcm(premix, af=left)) - a, 3)


# --------------------------------------------------------------------------- public API
def _attribution(used: list[tuple[str, Path, Asset | None]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for role, path, a in used:
        if str(path) in seen:
            continue
        seen.add(str(path))
        out.append({"role": role, "file": a.file if a else str(path), "license": a.license if a else "unknown",
                    "author": a.author if a else "", "source_url": a.source_url if a else "",
                    "attribution_required": a.attribution_required if a else True})
    return out


def attribution_text(items: list[dict[str, Any]]) -> str:
    lines = ["Audio attribution (generated by monovid-audio)", ""]
    if not items:
        lines.append("No third-party audio assets were used.")
    for it in items:
        lines.append(f"- {it['file']} [{it['role']}] by {it['author'] or 'unknown author'} - license: {it['license']}"
                     f" - {it['source_url'] or 'no source recorded'}")
        if it["license"] == "cc0":
            lines.append("    (CC0: attribution is not required, but is appreciated)")
        elif it["license"] == "commercial-ok":
            lines.append("    (commercial use allowed; credit the author as shown if the source asks for it)")
        else:
            lines.append("    (UNLICENSED / unknown: do not publish until the license is verified)")
    return "\n".join(lines) + "\n"


def mix(voice: str | Path, words: str | Path | dict[str, Any] | None = None,
        recipe: str | Path | dict[str, Any] | Recipe = "horror_rain", cues: list[Cue] | tuple[Cue, ...] | None = None,
        out: str | Path = "mixed.wav", *, library: Path | None = None, dry_run: bool = False,
        work_dir: Path | None = None, backend: str = "ffmpeg", strict_license: bool = True) -> MixReport:
    """Mix narration with an ambient bed, ducking, stingers and loudness normalization."""
    if backend != "ffmpeg":
        from .backends import mix_with_backend
        return mix_with_backend(backend, voice=voice, words=words, recipe=recipe, cues=cues, out=out,
                                library=library, dry_run=dry_run, work_dir=work_dir)
    ff.check_capabilities()
    voice, out = Path(voice), Path(out)
    if not voice.is_file():
        raise MissingAssetError(str(voice), "voice", [voice])
    _guard_output(out, [voice, *([Path(words)] if isinstance(words, (str, Path)) else [])])
    rec = load_recipe(recipe)
    lib = Library(library)
    warnings: list[str] = []
    wd_ctx = None
    if work_dir is None:
        if dry_run:
            wd = Path(tempfile.gettempdir()) / "mvaudio-dry"
        else:
            wd_ctx = tempfile.TemporaryDirectory(prefix="mvaudio-")
            wd = Path(wd_ctx.name)
    else:
        wd = Path(work_dir)
    try:
        if not dry_run:
            wd.mkdir(parents=True, exist_ok=True)
        # scratch files have fixed names, so two runs sharing a work_dir must take turns
        lock = file_lock(wd / ".mvaudio.lock") if work_dir is not None and not dry_run else nullcontext()
        with lock:
            report = _mix(voice, words, rec, cues, out, lib, dry_run, wd, warnings, strict_license)
        if wd_ctx:
            report.premix = None                      # temp dir is removed below
        return report
    finally:
        if wd_ctx:
            wd_ctx.cleanup()


def _mix(voice: Path, words_in: Any, rec: Recipe, cues_in: Any, out: Path, lib: Library, dry_run: bool,
         wd: Path, warnings: list[str], strict: bool) -> MixReport:
    pr = ff.probe(voice)
    vdur = pr.duration
    words = load_words(words_in)
    all_cues = list(cues_in) if cues_in is not None else cues_from_words(words)
    resolved = resolve_cues(all_cues, words, vdur, warnings)
    total = vdur + rec.tail_s
    used: list[tuple[str, Path, Asset | None]] = []

    # beds
    segs: list[_Seg] = []
    for name, ref, start in _plan_beds(rec, resolved, total, warnings):
        path = lib.resolve(ref, "bed" if name == Path(rec.bed or "").stem else f"beds.{name}", "bed")
        asset = _lookup(lib, path, strict, warnings, "bed")
        segs.append(_Seg(name, start, path, asset))
        used.append(("bed", path, asset))
    if segs:
        _layout(segs, total, rec.bed_crossfade_s)
        if rec.duck is None:
            warnings.append(f"recipe {rec.name!r} has a bed but no `duck` settings; the bed is NOT ducked under the voice")

    # stingers (plain sfx cues, plus the riser / hit / layers each scare cue expands into)
    stings: list[_Sting] = []
    dips: list[tuple[float, float]] = []

    def add_sting(name: str, requested: float, placed: float, gain: float = 0.0, pan: float | None = None) -> float:
        path = lib.resolve(rec.stingers.get(name, name), f"stingers.{name}", "stinger")
        asset = _lookup(lib, path, strict, warnings, "stinger")
        sd = ff.probe(path).duration
        if placed + sd > total + 1e-3:
            warnings.append(f"stinger {name!r} at {placed:.2f}s runs past the end ({placed + sd:.2f}s > {total:.2f}s); kept")
        o = rec.sting_opts(name)
        placed = max(placed - o["lead_s"], 0.0)            # start early so the sound's body lands on the cue
        stings.append(_Sting(name, requested, placed, path, asset, sd, o["fade_in_s"], o["fade_out_s"], o["gain_db"] + gain,
                             o["pan"] if pan is None else pan))
        used.append(("stinger", path, asset))
        return sd

    for c in (r for r in resolved if r.kind in ("sfx", "scare")):
        placed = min(max(c.requested_s, 0.0), vdur)
        if c.kind == "sfx":
            add_sting(c.name, c.requested_s, placed)
            continue
        sc = rec.scare
        gap_start = max(placed - sc.gap_s, 0.0)
        if sc.riser:
            rs = placed - sc.gap_s - ff.probe(lib.resolve(rec.stingers.get(sc.riser, sc.riser),
                                                          f"stingers.{sc.riser}", "stinger")).duration
            if rs < 0:
                warnings.append(f"scare at {placed:.2f}s: riser is longer than the lead-in; starting it at 0.00s (it will end late)")
            add_sting(sc.riser, rs, max(rs, 0.0))
        for name in (c.name, *sc.layers):
            add_sting(name, c.requested_s, placed)
        dips.append((gap_start, placed))

    if rec.scatter:
        wl = (words or {}).get("words") or []
        speech = analysis.voiced_windows(wl) if wl else analysis.detect_voiced(analysis.read_pcm(voice))
        speech = sorted([*speech, *((a - 0.5, b + 1.5) for a, b in dips)])     # keep scare gaps (and their bloom) clean
        for k, rule in enumerate(rec.scatter):
            for t, name, gain, pan in _scatter_events(rule, k, speech, total):
                add_sting(name, t, t, gain, pan)

    room_raw: Path | None = None
    rt_asset: Asset | None = None
    if rec.room_tone and rec.room_tone != "auto":
        room_raw = lib.resolve(rec.room_tone, "room_tone", "bed")
        rt_asset = _lookup(lib, room_raw, strict, warnings, "room tone")
        used.append(("room_tone", room_raw, rt_asset))

    layer_raw: list[tuple[Path, Asset | None]] = []
    for ly in rec.layers:
        lp = lib.resolve(ly.file, "layers", "bed")
        la = _lookup(lib, lp, strict, warnings, "layer")
        layer_raw.append((lp, la))
        used.append(("layer", lp, la))

    _guard_output(out, [p for _, p, _ in used])
    attribution = _attribution(used)
    plan_info = dict(stingers=[{"name": s.name, "requested_s": round(s.requested, 4), "placed_s": round(s.placed, 4),
                                "file": str(s.path)} for s in stings],
                     beds=[{"name": s.name, "start_s": round(s.start, 4), "file": str(s.path)} for s in segs])

    if vdur <= 0.001:                                  # empty narration: valid, empty output
        warnings.append("voice has zero duration; wrote an empty file")
        premix_cmd = [*ff.base_cmd(), "-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=stereo", "-t", "0", *_codec(out), str(out)]
        if not dry_run:
            out.parent.mkdir(parents=True, exist_ok=True)
            _atomic(out, lambda t: ff.run([*ff.base_cmd(), "-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=stereo", "-t", "0",
                                           *_codec(out), *_muxer(out), str(t)]))
        return MixReport(out, 0.0, 0.0, -70.0, -70.0, 0.0, None, plan_info["stingers"], plan_info["beds"], warnings,
                         attribution, premix_cmd, norm_mode="empty", commands=[premix_cmd], dry_run=dry_run)

    # unit render commands
    prep: list[list[str]] = []
    for s in segs:
        nxt = [x.start for x in segs if x.start > s.start]
        need = ((nxt[0] + rec.bed_crossfade_s / 2) if nxt else total) - s.start + rec.bed_crossfade_s
        s.unit, cmd = _unit(s.path, s.asset, need, rec, wd, warnings)
        if cmd:
            prep.append(cmd)
    room_unit: Path | None = None
    if rec.room_tone:
        if room_raw is None:                                  # "auto": synthesize the source first
            room_raw = wd / "room_tone_auto.wav"
            prep.append(_room_cmd(room_raw))
            if dry_run:
                room_unit = wd / "room_tone_unit.wav"
            else:
                ff.run(prep.pop())
        if room_unit is None:
            room_unit, room_unit_cmd = _unit(room_raw, rt_asset, total, rec, wd, warnings)
            if room_unit_cmd:
                prep.append(room_unit_cmd)
    layer_units: list[Path] = []
    if layer_raw and not segs:
        warnings.append("`layers` are mixed into the bed, but this recipe has no bed; layers ignored")
        layer_raw = []
    for lp, la in layer_raw:
        lu, lcmd = _unit(lp, la, total, rec, wd, warnings)
        layer_units.append(lu)
        if lcmd:
            prep.append(lcmd)
    ir: Path | None = None
    if rec.voice and rec.voice.reverb_s > 0:
        ir = wd / "voice_ir.wav"
        prep.append(_ir_cmd(rec.voice, ir))
    graph = _graph(rec, pr.channels, segs, stings, total, ir=ir is not None, room=room_unit is not None, dips=dips,
                   n_layers=len(layer_units))
    premix = wd / "premix.wav"
    cmd = [*ff.base_cmd(), *_inputs(voice, segs, stings, ir, room_unit, layer_units),
           *_filter_args(graph, wd, "graph.ffscript"),
           "-map", "[m]", "-c:a", "pcm_f32le", str(premix)]
    loud = rec.loudness
    final_pass2 = (f"loudnorm=I={loud.target_lufs}:TP={loud.true_peak_db}:LRA={loud.lra}:measured_I=<pass1>:"
                   "measured_LRA=<pass1>:measured_TP=<pass1>:measured_thresh=<pass1>:offset=<pass1>:linear=true")
    if dry_run:
        return MixReport(out, total, vdur, 0.0, 0.0, 0.0, None, plan_info["stingers"], plan_info["beds"], warnings,
                         attribution, cmd, graph=graph, commands=[*prep, cmd,
                         [*ff.base_cmd("info"), "-i", str(premix), "-af", final_pass2, str(out)]], dry_run=True)

    for p in prep:
        ff.run(p)
    for s in segs:                         # an empty unit would make `-stream_loop -1` spin forever
        if ff.probe(s.unit).duration < 0.05:
            raise MonovidAudioError(f"failed to prepare a loopable bed from {s.path} (empty unit {s.unit})")
    ff.run(cmd)
    delta = _voice_delta(voice, premix) if not segs and not stings and not rec.voice else None
    red = _bed_reduction(rec, pr.channels, voice, segs, total, wd, words, warnings, ir)
    out.parent.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def make(tmp: Path) -> None:
        holder["fin"], holder["mode"] = _normalize(premix, tmp, out, rec, warnings)

    _atomic(out, make)
    fin: ff.Loudness = holder["fin"]
    att_file = out.with_name(f"{out.stem}.attribution.txt")
    _atomic(att_file, lambda t: t.write_text(attribution_text(attribution), encoding="utf-8"))
    dur = ff.probe(out).duration
    if abs(dur - total) > 0.05 and not stings:
        warnings.append(f"output duration {dur:.3f}s differs from expected {total:.3f}s")
    keep = premix if premix.exists() else None
    return MixReport(out, dur, vdur, fin.i, fin.tp, fin.lra, red, plan_info["stingers"], plan_info["beds"], warnings,
                     attribution, cmd, voice_delta_db=delta, norm_mode=holder["mode"], graph=graph,
                     commands=[*prep, cmd], premix=keep, attribution_file=att_file)


def _guard_output(out: Path, inputs: list[Path]) -> None:
    for p in inputs:
        if out.exists() and p.exists() and out.samefile(p):
            raise MonovidAudioError(f"--out {out} would overwrite the input {p}; choose another path")


def _atomic(out: Path, writer: Any) -> None:
    """Write to a sibling temp file and rename; remove the temp on any failure."""
    tmp = out.with_name(f".{out.stem}.{uuid.uuid4().hex}.part{out.suffix}")
    try:
        writer(tmp)
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()

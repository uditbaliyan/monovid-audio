"""The mixing engine: bed (loop / switch / duck), stingers, two-pass loudness, atomic output."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import analysis, ff
from .cues import Cue, ResolvedCue, cues_from_words, load_words, resolve_cues
from .errors import LicenseError, MissingAssetError, MonovidAudioError
from .library import Asset, Library, check_license
from .recipe import Recipe, load_recipe

log = logging.getLogger(__name__)
SR = 48000
BED_XFADE_S = 1.5            # <<bed>> switch crossfade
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


# --------------------------------------------------------------------------- planning
def _lookup(lib: Library, path: Path, strict: bool, warnings: list[str], what: str) -> Asset | None:
    asset = lib.find(path)
    if asset is None:
        msg = f"{what} {path} is not in the asset index (no license on record)"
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
    x = BED_XFADE_S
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


def _layout(segs: list[_Seg], total: float) -> None:
    x = BED_XFADE_S
    n = len(segs)
    for k, s in enumerate(segs):
        lo = s.start - (x / 2 if k > 0 else 0.0)
        hi = (segs[k + 1].start + x / 2) if k + 1 < n else total
        s.length = max(hi - lo, 0.001)


def _voice_conv(channels: int) -> str:
    if channels == 1:
        return "aresample=48000,pan=stereo|c0=c0|c1=c0,aformat=sample_fmts=fltp"
    return STEREO


def _graph(rec: Recipe, channels: int, segs: list[_Seg], stings: list[_Sting], total: float,
           analysis_mode: bool = False) -> str:
    L: list[str] = []
    has_bed = bool(segs)
    L.append(f"[0:a]{_voice_conv(channels)},asplit=2[v][sc]" if has_bed else f"[0:a]{_voice_conv(channels)}[v]")
    labels = ["[v]"]
    if has_bed:
        for k, s in enumerate(segs):
            L.append(f"[{1 + k}:a]atrim=duration={s.length:.6f},asetpts=PTS-STARTPTS[s{k}]")
        cur = "[s0]"
        for k in range(1, len(segs)):
            nxt = f"[j{k}]"
            L.append(f"{cur}[s{k}]acrossfade=d={BED_XFADE_S}:c1=tri:c2=tri{nxt}")
            cur = nxt
        chain = [f"volume={rec.bed_gain_db}dB"]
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
    for n, s in enumerate(stings):
        ms = round(s.placed * 1000)
        L.append(f"[{base + n}:a]{STEREO},volume={rec.stinger_gain_db}dB,adelay={ms}|{ms}[st{n}]")
        labels.append(f"[st{n}]")
    if len(labels) > 1:
        L.append(f"{''.join(labels)}amix=inputs={len(labels)}:duration=longest:dropout_transition=0:normalize=0[m0]")
    else:
        L.append("[v]anull[m0]")
    L.append(f"[m0]apad=whole_dur={total:.6f}[m]" if (has_bed or rec.tail_s > 0) else "[m0]anull[m]")
    return ";".join(L)


def _inputs(voice: Path, segs: list[_Seg], stings: list[_Sting]) -> list[str]:
    a = ["-i", str(voice)]
    for s in segs:
        a += ["-stream_loop", "-1", "-i", str(s.unit)]
    for s in stings:
        a += ["-i", str(s.path)]
    return a


def _filter_args(graph: str, wd: Path, name: str) -> list[str]:
    if len(graph) <= SCRIPT_THRESHOLD:
        return ["-filter_complex", graph]
    script = wd / name
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(graph, encoding="utf-8")
    return ["-filter_complex_script", str(script)]


# --------------------------------------------------------------------------- loudness
def _codec(out: Path) -> list[str]:
    ext = out.suffix.lower()
    if ext == ".flac":
        return ["-c:a", "flac", "-sample_fmt", "s32"]
    if ext in (".wav", ".wave", ""):
        return ["-c:a", "pcm_s24le"]
    return []


def _lim(db: float) -> str:
    return f"alimiter=limit={min(1.0, max(0.0625, 10 ** (db / 20))):.5f}:level=disabled"


def _render(premix: Path, af: str, dest: Path, out: Path) -> None:
    ff.run([*ff.base_cmd(), "-i", str(premix), "-af", af, "-ar", str(SR), "-ac", "2", *_codec(out),
            "-f", "wav" if out.suffix.lower() in (".wav", ".wave", "") else out.suffix.lstrip("."), str(dest)])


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
                   words: dict[str, Any] | None, warnings: list[str]) -> float | None:
    if not segs or not rec.duck:
        return None
    graph = _graph(rec, channels, segs, [], total, analysis_mode=True)
    raw, duck = wd / "bed_raw.wav", wd / "bed_duck.wav"
    tail = "aformat=channel_layouts=mono,aresample=16000"
    graph += f";[braw]{tail}[o1];[bd]{tail}[o2]"
    ff.run([*ff.base_cmd(), *_inputs(voice, segs, []), *_filter_args(graph, wd, "graph_analysis.ffscript"),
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
        _layout(segs, total)

    # stingers
    stings: list[_Sting] = []
    for c in (r for r in resolved if r.kind == "sfx"):
        ref = rec.stingers.get(c.name, c.name)
        path = lib.resolve(ref, f"stingers.{c.name}", "stinger")
        asset = _lookup(lib, path, strict, warnings, "stinger")
        placed = min(max(c.requested_s, 0.0), vdur)
        sd = ff.probe(path).duration
        if placed + sd > total + 1e-3:
            warnings.append(f"stinger {c.name!r} at {placed:.2f}s runs past the end ({placed + sd:.2f}s > {total:.2f}s); kept")
        stings.append(_Sting(c.name, c.requested_s, placed, path, asset, sd))
        used.append(("stinger", path, asset))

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
                                           *_codec(out), "-f", "wav", str(t)]))
        return MixReport(out, 0.0, 0.0, -70.0, -70.0, 0.0, None, plan_info["stingers"], plan_info["beds"], warnings,
                         attribution, premix_cmd, norm_mode="empty", commands=[premix_cmd], dry_run=dry_run)

    # unit render commands
    prep: list[list[str]] = []
    for s in segs:
        nxt = [x.start for x in segs if x.start > s.start]
        need = ((nxt[0] + BED_XFADE_S / 2) if nxt else total) - s.start + BED_XFADE_S
        s.unit, cmd = _unit(s.path, s.asset, need, rec, wd, warnings)
        if cmd:
            prep.append(cmd)
    graph = _graph(rec, pr.channels, segs, stings, total)
    premix = wd / "premix.wav"
    cmd = [*ff.base_cmd(), *_inputs(voice, segs, stings), *_filter_args(graph, wd, "graph.ffscript"),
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
    delta = _voice_delta(voice, premix) if not segs and not stings else None
    red = _bed_reduction(rec, pr.channels, voice, segs, total, wd, words, warnings)
    out.parent.mkdir(parents=True, exist_ok=True)
    holder: dict[str, Any] = {}

    def make(tmp: Path) -> None:
        holder["fin"], holder["mode"] = _normalize(premix, tmp, out, rec, warnings)

    _atomic(out, make)
    fin: ff.Loudness = holder["fin"]
    att_file = out.with_name(f"{out.stem}.attribution.txt")
    att_file.write_text(attribution_text(attribution), encoding="utf-8")
    dur = ff.probe(out).duration
    if abs(dur - total) > 0.05 and not stings:
        warnings.append(f"output duration {dur:.3f}s differs from expected {total:.3f}s")
    keep = premix if premix.exists() else None
    return MixReport(out, dur, vdur, fin.i, fin.tp, fin.lra, red, plan_info["stingers"], plan_info["beds"], warnings,
                     attribution, cmd, voice_delta_db=delta, norm_mode=holder["mode"], graph=graph,
                     commands=[*prep, cmd], premix=keep, attribution_file=att_file)


def _atomic(out: Path, writer: Any) -> None:
    """Write to a sibling temp file and rename; remove the temp on any failure."""
    tmp = out.with_name(f".{out.stem}.{os.getpid()}.part{out.suffix}")
    try:
        writer(tmp)
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()

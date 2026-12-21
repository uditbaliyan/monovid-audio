"""mvaudio command line."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .doctor import format_checks, run_doctor
from .errors import MonovidAudioError


def _p() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mvaudio", description="Mix narration with ambience, ducking, stingers, loudness.")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mix", help="mix a narration file")
    m.add_argument("voice")
    m.add_argument("--words", help="words.json from monovid+ (cue + timing source)")
    m.add_argument("--recipe", default="horror_rain")
    m.add_argument("--out", default="mixed.wav")
    m.add_argument("--tail", type=float, help="extra bed seconds after the voice (overrides the recipe)")
    m.add_argument("--library", type=Path)
    m.add_argument("--work-dir", type=Path)
    m.add_argument("--backend", default="ffmpeg", choices=["ffmpeg", "arrange"])
    m.add_argument("--allow-unlicensed", action="store_true", help="warn instead of failing on unindexed assets")
    m.add_argument("--dry-run", action="store_true")
    m.add_argument("--json", action="store_true")
    a = sub.add_parser("add", help="add a licensed asset to the library")
    a.add_argument("file")
    a.add_argument("--kind", required=True, choices=["bed", "stinger", "foley"])
    a.add_argument("--license")
    a.add_argument("--source")
    a.add_argument("--author", default="")
    a.add_argument("--loopable", action="store_true")
    a.add_argument("--library", type=Path)
    ls = sub.add_parser("list", help="list library assets")
    ls.add_argument("--kind", choices=["bed", "stinger", "foley"])
    ls.add_argument("--library", type=Path)
    sub.add_parser("recipes", help="list available recipes")
    d = sub.add_parser("demo-assets", help="synthesize CC0 demo assets into the library")
    d.add_argument("--library", type=Path)
    dr = sub.add_parser("doctor", help="check ffmpeg and the library")
    dr.add_argument("--library", type=Path)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _p().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    try:
        return _run(args)
    except (MonovidAudioError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


def _run(a: argparse.Namespace) -> int:
    from . import library as L
    from .demo import generate_demo_assets
    from .mixer import mix
    from .recipe import list_recipes, load_recipe

    if a.cmd == "mix":
        rec = load_recipe(a.recipe)
        if a.tail is not None:
            rec = rec.with_tail(a.tail)
        r = mix(a.voice, a.words, rec, out=a.out, library=a.library, dry_run=a.dry_run, work_dir=a.work_dir,
                backend=a.backend, strict_license=not a.allow_unlicensed)
        if a.json:
            print(json.dumps(r.to_dict(), indent=2))
        elif a.dry_run:
            print("planned graph:\n" + r.graph + "\n")
            for c in r.commands:
                print(" ".join(c) + "\n")
        else:
            print(f"{r.out}  {r.duration_s:.2f}s  {r.integrated_lufs:.1f} LUFS  {r.true_peak_db:.1f} dBTP  "
                  f"LRA {r.lra:.1f}  bed ducked {r.bed_reduction_db if r.bed_reduction_db is not None else '-'} dB")
            for w in r.warnings:
                print(f"warning: {w}", file=sys.stderr)
        return 0
    if a.cmd == "add":
        e = L.Library(a.library).add(a.file, a.kind, a.license, a.source, a.author, a.loopable)
        print(f"{e.file}  {e.kind}  {e.license}  {e.lufs} LUFS  {e.duration_s}s  sha256:{e.sha256[:12]}")
        return 0
    if a.cmd == "list":
        for e in L.Library(a.library).assets():
            if a.kind in (None, e.kind):
                print(f"{e.kind:8} {e.file:36} {e.license:14} {e.duration_s:8.2f}s {e.lufs:7.1f} LUFS"
                      f"{'  loopable' if e.loopable else ''}")
        return 0
    if a.cmd == "recipes":
        for name, where in list_recipes():
            print(f"{name:24} {where}")
        return 0
    if a.cmd == "demo-assets":
        added = generate_demo_assets(a.library)
        print("\n".join(f"added {f}" for f in added) or "demo assets already present")
        return 0
    if a.cmd == "doctor":
        checks = run_doctor(a.library)
        print(format_checks(checks))
        return 1 if any(c.status == "FAIL" for c in checks) else 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

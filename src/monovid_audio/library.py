"""Licensed asset library: beds / stingers / foley plus index.yaml. Refuses unlicensed audio."""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from . import ff
from .errors import LicenseError, MissingAssetError, MonovidAudioError
from .locking import file_lock
from .recipe import home

log = logging.getLogger(__name__)
LICENSES = ("cc0", "commercial-ok")
KINDS = ("bed", "stinger", "foley")
KIND_DIR = {"bed": "beds", "stinger": "stingers", "foley": "foley"}


@dataclass
class Asset:
    file: str
    kind: str
    license: str
    source_url: str
    author: str = ""
    loopable: bool = False
    lufs: float = -70.0
    duration_s: float = 0.0
    sha256: str = ""

    @property
    def attribution_required(self) -> bool:
        return self.license != "cc0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_license(license_: str | None, what: str = "asset") -> str:
    lic = (license_ or "").strip().lower()
    if not lic:
        raise LicenseError(f"{what} has no license; allowed: {', '.join(LICENSES)}")
    if lic not in LICENSES:
        raise LicenseError(f"{what}: license {license_!r} is not accepted; allowed: {', '.join(LICENSES)}")
    return lic


class Library:
    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root).expanduser() if root else home()
        self.index_path = self.root / "index.yaml"

    # ---- index io -------------------------------------------------------------------
    def raw_index(self) -> list[dict[str, Any]]:
        if not self.index_path.is_file():
            return []
        try:
            data = yaml.safe_load(self.index_path.read_text(encoding="utf-8")) or []
        except yaml.YAMLError as e:
            raise MonovidAudioError(f"{self.index_path}: invalid YAML: {e}") from e
        if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
            raise MonovidAudioError(f"{self.index_path}: index must be a list of mappings")
        return data

    def assets(self) -> list[Asset]:
        out = []
        for d in self.raw_index():
            known = {k: v for k, v in d.items() if k in Asset.__dataclass_fields__}
            known.setdefault("license", "")
            known.setdefault("source_url", "")
            if not known.get("file") or not known.get("kind"):
                raise MonovidAudioError(f"{self.index_path}: entry needs 'file' and 'kind': {d}")
            out.append(Asset(**known))
        return out

    def _write(self, entries: list[Asset]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_name(f".index.{os.getpid()}.tmp")
        tmp.write_text(yaml.safe_dump([asdict(e) for e in entries], sort_keys=False, allow_unicode=True),
                       encoding="utf-8")
        os.replace(tmp, self.index_path)

    # ---- lookup ---------------------------------------------------------------------
    def find(self, path: Path) -> Asset | None:
        """Match a resolved file against the index by library-relative path, then by content hash."""
        entries = self.assets()
        try:
            rel: str | None = path.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            rel = None
        hit = next((e for e in entries if rel is not None and e.file == rel), None)
        if hit and (not hit.sha256 or hit.sha256 == sha256_file(path)):
            return hit      # a file swapped in place must not inherit the old license
        digest = sha256_file(path)
        return next((e for e in entries if e.sha256 == digest), None)

    def resolve(self, ref: str, field: str, kind: str | None = None) -> Path:
        p = Path(ref).expanduser()
        searched: list[Path] = []
        if p.is_absolute():
            searched.append(p)
        else:
            searched.append(self.root / p)
        if searched[0].is_file():
            return searched[0]
        if p.suffix == "" and len(p.parts) == 1:           # bare name -> look it up in the index
            for e in self.assets():
                if (kind is None or e.kind == kind) and Path(e.file).stem == p.name:
                    cand = self.root / e.file
                    searched.append(cand)
                    if cand.is_file():
                        return cand
            searched.extend(self.root / KIND_DIR.get(kind or "", "") / f"{p.name}{x}" for x in (".wav", ".flac"))
        raise MissingAssetError(ref, field, searched)

    # ---- add ------------------------------------------------------------------------
    def add(self, src: Path | str, kind: str, license: str | None, source_url: str | None,
            author: str = "", loopable: bool = False) -> Asset:
        src = Path(src)
        lic = check_license(license, str(src))
        if not (source_url or "").strip():
            raise LicenseError(f"{src}: --source (source_url) is required so provenance can be audited")
        if kind not in KINDS:
            raise MonovidAudioError(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
        if not src.is_file():
            raise MissingAssetError(str(src), "add", [src])
        digest = sha256_file(src)
        # the whole read-check-copy-write must be exclusive, or concurrent adds drop each other's entries
        with file_lock(self.root / ".index.lock"):
            return self._add_locked(src, digest, kind, lic, (source_url or "").strip(), author, loopable)

    def _add_locked(self, src: Path, digest: str, kind: str, lic: str, source_url: str, author: str,
                    loopable: bool) -> Asset:
        entries = self.assets()
        for e in entries:
            if e.sha256 == digest:
                stored = self.root / e.file
                if not stored.is_file():                  # deleted from disk: put it back
                    stored.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, stored)
                log.info("already indexed: %s", e.file)
                return e
        pr = ff.probe(src)
        loud = ff.measure(src)
        dest_dir = self.root / KIND_DIR[kind]
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / src.name
        if dest.exists():
            dest = dest_dir / f"{src.stem}-{digest[:8]}{src.suffix}"
        shutil.copyfile(src, dest)
        entry = Asset(file=dest.relative_to(self.root).as_posix(), kind=kind, license=lic,
                      source_url=source_url, author=author, loopable=loopable,
                      lufs=round(loud.i, 2), duration_s=round(pr.duration, 3), sha256=digest)
        self._write([*entries, entry])
        return entry

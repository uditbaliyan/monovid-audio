"""Exception hierarchy. Every error raised on purpose derives from MonovidAudioError."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path


class MonovidAudioError(Exception):
    """Base class for all monovid-audio errors."""


class MissingAssetError(MonovidAudioError):
    def __init__(self, asset: str, field: str, searched: Sequence[Path | str]) -> None:
        self.asset, self.field, self.searched = asset, field, [str(p) for p in searched]
        where = "\n  ".join(self.searched) or "(nowhere)"
        super().__init__(f"asset {asset!r} (recipe field {field!r}) not found; searched:\n  {where}")


class LicenseError(MonovidAudioError):
    """Asset has no license, or one other than cc0 / commercial-ok."""


class FFmpegError(MonovidAudioError):
    def __init__(self, message: str, cmd: Sequence[str] | None = None, stderr: str = "") -> None:
        self.cmd = list(cmd or [])
        self.stderr_tail = "\n".join(stderr.strip().splitlines()[-20:])
        text = message + (f"\n--- last ffmpeg stderr lines ---\n{self.stderr_tail}" if self.stderr_tail else "")
        super().__init__(text)


class RecipeError(MonovidAudioError):
    def __init__(self, message: str, path: str | Path = "<dict>", field: str = "") -> None:
        self.path, self.field = str(path), field
        super().__init__(f"{path}: {message}" + (f" [field: {field}]" if field else ""))


class BackendError(MonovidAudioError):
    """Requested mixing backend is unavailable."""

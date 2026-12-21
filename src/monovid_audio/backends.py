"""Optional mixing backends. Only `ffmpeg` (built in) is implemented end to end."""
from __future__ import annotations

from typing import Any

from .errors import BackendError


def mix_with_backend(name: str, **kw: Any) -> Any:
    if name != "arrange":
        raise BackendError(f"unknown backend {name!r}; choose 'ffmpeg' or 'arrange'")
    try:
        import audio_arrange  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as e:
        raise BackendError("backend 'arrange' needs the optional package: pip install 'monovid-audio[arrange]'") from e
    raise BackendError("backend 'arrange' is a placeholder adapter: the audio-arrange API has not been verified, "
                       "so it is not wired up. Use backend='ffmpeg' (default).")

"""monovid-audio: mix narration with ambience, ducking, stingers and loudness normalization."""
from __future__ import annotations

from .cues import Cue
from .errors import BackendError, FFmpegError, LicenseError, MissingAssetError, MonovidAudioError, RecipeError
from .library import Asset, Library
from .mixer import MixReport, mix
from .recipe import Recipe, load_recipe

__version__ = "0.1.0"
__all__ = ["Asset", "BackendError", "Cue", "FFmpegError", "LicenseError", "Library", "MissingAssetError",
           "MixReport", "MonovidAudioError", "Recipe", "RecipeError", "load_recipe", "mix"]

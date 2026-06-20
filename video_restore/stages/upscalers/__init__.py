"""Upscaler backend registry.

To add a new upscaling model:
  1. Write a module here (see nvvfx.py / realesrgan.py) exposing
         build(factor, in_width, in_height, device_index, **opts) -> Upscaler | None
     where the returned object follows the Upscaler protocol in base.py
     (input/output: (1,3,H,W) float[0,1] CUDA RGB, scaled by `factor`).
  2. Register it in _BUILDERS below.
  3. It is then selectable via --upscaler <name>.

A builder returns None to mean "unavailable, run with upscale off". It may
raise for genuine misconfiguration (e.g. missing weights it was explicitly told
to use).
"""

from __future__ import annotations

from collections.abc import Callable

from .base import Upscaler
from . import nvvfx, realesrgan

# name -> builder. Imports of optional heavy backends stay lazy inside build().
_BUILDERS: dict[str, Callable[..., Upscaler | None]] = {
    "nvvfx": nvvfx.build,
    "realesrgan": realesrgan.build,
}


def available() -> list[str]:
    return list(_BUILDERS)


def build_upscaler(name: str, factor: int, in_width: int, in_height: int,
                   device_index: int = 0, **opts) -> Upscaler | None:
    """Build the named upscaler, or None if factor<=1 or the backend is unavailable."""
    if factor <= 1:
        return None
    try:
        builder = _BUILDERS[name]
    except KeyError:
        raise ValueError(
            f"Unknown upscaler '{name}'. Available: {', '.join(_BUILDERS)}"
        ) from None
    return builder(factor=factor, in_width=in_width, in_height=in_height,
                   device_index=device_index, **opts)

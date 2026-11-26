"""Streaming video restoration pipeline CLI.

Pipeline: (lada mosaic removal) -> (nvidia-vfx upscale) -> (nvidia-vfx / RIFE interpolation)
-> (ffmpeg av1_nvenc encode) -> remux original audio.

See SPEC.md for the authoritative design.
"""

__version__ = "0.1.0"

"""nvidia-vfx VideoFrameGeneration interpolation backend (alternative to RIFE).

Same contract as RifeInterpolator: (1,3,H,W) float[0,1] cuda RGB in and out, and
stream() emits exactly num_input * multiplier frames. The SDK wants (3,H,W)
float32 DLPack arrays and returns a capsule over SDK-owned memory, so outputs are
cloned before the next run(). Shot-change detection is done by the SDK.

build() returns None (instead of raising) if nvvfx is unavailable or load()
fails, so the pipeline can fall back to RIFE.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import torch

from .rife import interpolation_stream

logger = logging.getLogger("video_restore")

MODES = ("LOW", "MEDIUM", "HIGH")


class NvvfxInterpolator:
    """Wraps a loaded VideoFrameGeneration. Keep alive across frames; close() when done."""

    def __init__(self, fg):
        self._fg = fg

    @torch.inference_mode()
    def interpolate(self, img0: torch.Tensor, img1: torch.Tensor, timestep: float) -> torch.Tensor:
        a = img0.squeeze(0).to(dtype=torch.float32).contiguous()
        b = img1.squeeze(0).to(dtype=torch.float32).contiguous()
        stream_ptr = torch.cuda.current_stream(a.device).cuda_stream
        out = self._fg.run_at_timestep(a, b, timestep, stream_ptr=stream_ptr)
        return torch.from_dlpack(out.image).clone().unsqueeze(0)

    def stream(self, frames: Iterator[torch.Tensor], multiplier: int) -> Iterator[torch.Tensor]:
        return interpolation_stream(self.interpolate, frames, multiplier)

    def close(self) -> None:
        try:
            self._fg.close()
        except Exception:  # noqa: BLE001 - best-effort cleanup
            pass


def build(width: int, height: int, device_index: int = 0,
          mode: str = "HIGH") -> NvvfxInterpolator | None:
    try:
        from nvvfx import VideoFrameGeneration
    except Exception as e:  # noqa: BLE001
        logger.warning("nvidia-vfx VideoFrameGeneration unavailable (%s).", e)
        return None
    try:
        m = getattr(VideoFrameGeneration.Mode, mode.upper(), VideoFrameGeneration.Mode.HIGH)
        fg = VideoFrameGeneration(mode=m, automatic_shot_change_detection_enabled=True,
                                  device=device_index)
        fg.input_width = width
        fg.input_height = height
        fg.load()
        logger.info("nvidia-vfx frame generation loaded: %dx%d (mode=%s)", width, height, m.name)
        return NvvfxInterpolator(fg)
    except Exception as e:  # noqa: BLE001
        logger.warning("nvidia-vfx frame generation load() failed (%s).", e)
        return None

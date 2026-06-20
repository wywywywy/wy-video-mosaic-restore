"""nvidia-vfx VideoSuperRes upscale backend.

The nvvfx SDK wants (3,H,W) float32 [0,1] DLPack arrays, so we squeeze/unsqueeze
around the pipeline's (1,3,H,W) standard. build() returns None (instead of
raising) if nvvfx is unavailable or load() fails, so a box without working nvvfx
(e.g. some Linux configs) degrades to upscale-off rather than crashing.
"""

from __future__ import annotations

import logging

import torch

from .base import Upscaler

logger = logging.getLogger("video_restore")


class NvvfxUpscaler:
    """Wraps a loaded VideoSuperRes. Keep alive across frames; close() when done."""

    def __init__(self, sr, factor: int):
        self._sr = sr
        self.factor = factor

    @torch.inference_mode()
    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        chw = frame.squeeze(0).to(dtype=torch.float32).contiguous()
        stream_ptr = torch.cuda.current_stream(chw.device).cuda_stream
        out = self._sr.run(chw, stream_ptr=stream_ptr)
        # The capsule references SDK-owned memory; clone before the next run().
        up = torch.from_dlpack(out.image).clone()
        return up.unsqueeze(0)

    def close(self) -> None:
        try:
            self._sr.close()
        except Exception:  # noqa: BLE001 - best-effort cleanup
            pass


def build(factor: int, in_width: int, in_height: int, device_index: int = 0,
          quality: str = "HIGH", **_) -> Upscaler | None:
    try:
        from nvvfx import VideoSuperRes
    except Exception as e:  # noqa: BLE001
        logger.warning("nvidia-vfx unavailable (%s); skipping upscale.", e)
        return None
    try:
        ql = getattr(VideoSuperRes.QualityLevel, quality, VideoSuperRes.QualityLevel.HIGH)
        sr = VideoSuperRes(quality=ql, device=device_index)
        sr.output_width = in_width * factor
        sr.output_height = in_height * factor
        sr.load()
        logger.info("nvidia-vfx upscale loaded: %dx%d -> %dx%d (quality=%s)",
                    in_width, in_height, in_width * factor, in_height * factor, quality)
        return NvvfxUpscaler(sr, factor)
    except Exception as e:  # noqa: BLE001
        logger.warning("nvidia-vfx load() failed (%s); skipping upscale.", e)
        return None

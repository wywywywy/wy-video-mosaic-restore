"""RIFE 4.26 interpolation stage.

Wraps the vendored IFNet. Operates on CUDA float tensors in [0,1], shape
(1,3,H,W), RGB. Provides a streaming generator with a 2-frame rolling buffer so
memory stays constant regardless of clip length.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..rife_model.ifnet import IFNet

# Coarsest pyramid scale is 16x with two /2 downsamples per block -> pad to 64.
_PAD_MULTIPLE = 64
_SCALE_LIST = (16, 8, 4, 2, 1)  # scale=1.0


class RifeInterpolator:
    def __init__(self, weights_path: str | Path, device: str = "cuda", fp16: bool = True):
        self.device = torch.device(device)
        self.fp16 = fp16 and self.device.type == "cuda"
        self.dtype = torch.float16 if self.fp16 else torch.float32

        model = IFNet()
        state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        # Strip DataParallel "module." prefix; ignore training-only submodules.
        converted = {k.replace("module.", ""): v for k, v in state.items() if "module." in k}
        model.load_state_dict(converted, strict=False)
        model.eval().to(self.device)
        if self.fp16:
            model.half()
        self.model = model

    @staticmethod
    def _pad(t: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        _, _, h, w = t.shape
        ph = ((h - 1) // _PAD_MULTIPLE + 1) * _PAD_MULTIPLE
        pw = ((w - 1) // _PAD_MULTIPLE + 1) * _PAD_MULTIPLE
        return F.pad(t, (0, pw - w, 0, ph - h)), (h, w)

    @torch.inference_mode()
    def interpolate(self, img0: torch.Tensor, img1: torch.Tensor, timestep: float) -> torch.Tensor:
        """img0/img1: (1,3,H,W) float [0,1] on device. Returns same shape/format."""
        p0, (h, w) = self._pad(img0.to(self.dtype))
        p1, _ = self._pad(img1.to(self.dtype))
        merged = self.model(torch.cat((p0, p1), 1), timestep, _SCALE_LIST)
        return merged[:, :, :h, :w].clamp(0, 1).float()

    def stream(self, frames: Iterator[torch.Tensor], multiplier: int) -> Iterator[torch.Tensor]:
        return interpolation_stream(self.interpolate, frames, multiplier)


@torch.inference_mode()
def interpolation_stream(interpolate: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
                         frames: Iterator[torch.Tensor], multiplier: int) -> Iterator[torch.Tensor]:
    """Yield interpolated stream. For N=multiplier, inserts N-1 frames per gap.

    Shared by every interpolator backend (RIFE, nvvfx); `interpolate(prev, cur, t)`
    takes/returns (1,3,H,W) float[0,1] on device.

    Output count = num_input * N exactly: each input frame contributes itself
    plus N-1 frames toward the next; the final frame is duplicated N-1 times so
    the output duration equals the input video duration (output fps = in fps * N),
    keeping A/V in sync without progressive drift.
    """
    if multiplier <= 1:
        yield from frames
        return
    timesteps = [i / multiplier for i in range(1, multiplier)]
    prev: torch.Tensor | None = None
    for cur in frames:
        if prev is None:
            yield cur
            prev = cur
            continue
        for t in timesteps:
            yield interpolate(prev, cur, t)
        yield cur
        prev = cur
    # Tail: pad the last frame so total == num_input * N (exact duration match).
    if prev is not None:
        for _ in range(multiplier - 1):
            yield prev


def frame_to_tensor(frame_rgb_uint8: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    """HxWx3 uint8 RGB (numpy or torch) -> (1,3,H,W) float[0,1] on device."""
    if isinstance(frame_rgb_uint8, np.ndarray):
        # decode frames come from np.frombuffer (read-only); copy to silence the
        # torch.from_numpy non-writable warning. ~0.5MB/frame, negligible vs inference.
        t = torch.from_numpy(np.ascontiguousarray(frame_rgb_uint8).copy())
    else:
        t = frame_rgb_uint8
    t = t.to(device)
    return t.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)


def tensor_to_rgb_uint8(t: torch.Tensor) -> np.ndarray:
    """(1,3,H,W) float[0,1] -> HxWx3 uint8 RGB numpy (CPU)."""
    arr = t.squeeze(0).permute(1, 2, 0).mul(255.0).round().clamp(0, 255).to(torch.uint8)
    return arr.cpu().numpy()

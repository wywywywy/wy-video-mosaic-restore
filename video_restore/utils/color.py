"""Frame -> raw rgb24 bytes conversion for the encoder pipe.

The ffmpeg rawvideo pipe is configured for **rgb24**, so frames handed to the
Encoder must be HxWx3 uint8 **RGB**, C-contiguous, on CPU. Sources are
responsible for producing RGB (the lada source flips its BGR frames at the
boundary); this module only handles the device/dtype/contiguity move to bytes.
"""

from __future__ import annotations

import numpy as np


def to_rgb24_bytes(frame) -> bytes:
    """Convert a frame (numpy or torch, HxWx3 uint8 RGB) to raw rgb24 bytes.

    Accepts torch tensors (any device) or numpy arrays. The caller is responsible
    for the frame already being in RGB channel order; this only handles the
    device/layout/contiguity move to packed bytes.
    """
    arr = _to_numpy_uint8(frame)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    return arr.tobytes()


def _to_numpy_uint8(frame) -> np.ndarray:
    if isinstance(frame, np.ndarray):
        arr = frame
    else:  # torch tensor
        t = frame.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        arr = t.numpy()
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr

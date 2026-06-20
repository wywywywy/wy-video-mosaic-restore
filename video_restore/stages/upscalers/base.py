"""Upscaler backend interface.

Every upscale backend conforms to this protocol so they are interchangeable in
the pipeline. The frame contract is the pipeline standard:

    input : (1,3,H,W) float[0,1] CUDA tensor, RGB
    output: (1,3,H*factor,W*factor) float[0,1] CUDA tensor, RGB

A backend keeps its model resident across frames; the pipeline calls it per
frame and calls close() once at the end.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class Upscaler(Protocol):
    factor: int

    def __call__(self, frame: torch.Tensor) -> torch.Tensor: ...

    def close(self) -> None: ...

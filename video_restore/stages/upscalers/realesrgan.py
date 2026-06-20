"""Real-ESRGAN / ESRGAN (RRDBNet) upscale backend.

Loads any ESRGAN-family `.pth` (RealESRGAN_x4plus, x4plus-anime-6B, 4x-UltraSharp,
x2plus, plain ESRGAN, ...). The model's `scale`, `num_block`, `num_feat` and
`num_grow_ch` are inferred from the checkpoint, so no per-model config is needed.

The model has a fixed native scale (x1/x2/x4); the backend runs it then resizes
to the pipeline's requested `factor` if they differ. Optional tiling keeps VRAM
bounded for large frames / 4x output.

Requires --upscale-model PATH (there is no bundled default weight).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .base import Upscaler
from .rrdbnet import RRDBNet

logger = logging.getLogger("video_restore")

# conv_first input channels -> native scale (RRDBNet pixel-unshuffles small scales).
_INCH_TO_SCALE = {3: 4, 12: 2, 48: 1}


def _extract_state_dict(raw: dict) -> dict:
    if "params_ema" in raw:
        return raw["params_ema"]
    if "params" in raw:
        return raw["params"]
    return raw


def _convert_old_arch(sd: dict) -> dict:
    """Convert an old-arch ESRGAN checkpoint (model.0/model.1.sub.* keys, used by
    4x-UltraSharp, UltraMix, plain ESRGAN, ...) to Real-ESRGAN RRDBNet key names.

    For 4x models the two architectures are forward-identical, so this is a pure
    key rename. Only 4x old-arch is supported (non-4x uses a different forward).
    """
    sub_idxs = [int(k.split(".")[3]) for k in sd
                if k.startswith("model.1.sub.") and k.split(".")[3].isdigit()]
    num_block = max(sub_idxs)  # trunk conv lives at sub.{num_block}; RRDBs are 0..num_block-1
    top_idxs = sorted({int(k.split(".")[1]) for k in sd if k.split(".")[1].isdigit()})
    upconv_idxs = top_idxs[2:-2]  # between conv_first/trunk and the two HR convs
    if len(upconv_idxs) != 2:
        raise ValueError(
            f"Unsupported old-arch ESRGAN model: found {len(upconv_idxs)} upsample "
            f"conv(s) (only 4x / 2 upsample convs is supported)."
        )
    hr0_idx, last_idx = top_idxs[-2], top_idxs[-1]

    new: dict = {}
    for k, v in sd.items():
        p = k.split(".")
        top, suffix = int(p[1]), p[-1]
        if top == 0:
            new[f"conv_first.{suffix}"] = v
        elif top == 1:
            sub_i = int(p[3])
            if sub_i == num_block:
                new[f"conv_body.{suffix}"] = v
            else:
                rdb = p[4].replace("RDB", "rdb")   # RDB1 -> rdb1
                new[f"body.{sub_i}.{rdb}.{p[5]}.{suffix}"] = v  # drop the Sequential '.0.'
        elif top == upconv_idxs[0]:
            new[f"conv_up1.{suffix}"] = v
        elif top == upconv_idxs[1]:
            new[f"conv_up2.{suffix}"] = v
        elif top == hr0_idx:
            new[f"conv_hr.{suffix}"] = v
        elif top == last_idx:
            new[f"conv_last.{suffix}"] = v
    return new


def _normalize(sd: dict) -> dict:
    """Old-arch ESRGAN checkpoints use model.* keys; convert them to RRDBNet keys."""
    return _convert_old_arch(sd) if "model.0.weight" in sd else sd


def _infer_arch(sd: dict) -> dict:
    cf = sd["conv_first.weight"]
    num_feat = cf.shape[0]
    in_ch = cf.shape[1]
    scale = _INCH_TO_SCALE.get(in_ch)
    if scale is None:
        raise ValueError(
            f"Unrecognised conv_first in-channels ({in_ch}); not an RRDBNet checkpoint."
        )
    block_idxs = [int(k.split(".")[1]) for k in sd
                  if k.startswith("body.") and k.split(".")[1].isdigit()]
    num_block = max(block_idxs) + 1 if block_idxs else 23
    num_grow_ch = sd["body.0.rdb1.conv1.weight"].shape[0]
    return dict(scale=scale, num_feat=num_feat, num_block=num_block, num_grow_ch=num_grow_ch)


class RealEsrganUpscaler:
    def __init__(self, model: RRDBNet, native_scale: int, factor: int,
                 device: torch.device, dtype: torch.dtype, tile: int, tile_pad: int = 10):
        self.model = model
        self.native_scale = native_scale
        self.factor = factor
        self.device = device
        self.dtype = dtype
        self.tile = tile
        self.tile_pad = tile_pad

    @torch.inference_mode()
    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        # channels_last (NHWC) lets cuDNN use faster tensor-core conv kernels for
        # this conv-heavy net (~25% faster in fp16); numerically identical.
        x = frame.to(self.dtype).contiguous(memory_format=torch.channels_last)
        _, _, h, w = x.shape
        out = self._tiled(x) if self.tile > 0 else self.model(x)
        out = out.clamp_(0, 1)
        target = (h * self.factor, w * self.factor)
        if out.shape[-2:] != target:
            out = F.interpolate(out.float(), size=target, mode="bicubic", align_corners=False).clamp_(0, 1)
        return out.float()

    def _tiled(self, img: torch.Tensor) -> torch.Tensor:
        b, c, h, w = img.shape
        s, tile, pad = self.native_scale, self.tile, self.tile_pad
        out = img.new_zeros((b, c, h * s, w * s))
        for y in range(math.ceil(h / tile)):
            for x in range(math.ceil(w / tile)):
                iy, ix = y * tile, x * tile
                iy2, ix2 = min(iy + tile, h), min(ix + tile, w)
                py, px = max(iy - pad, 0), max(ix - pad, 0)
                py2, px2 = min(iy2 + pad, h), min(ix2 + pad, w)
                tile_out = self.model(img[:, :, py:py2, px:px2])
                ty, tx = (iy - py) * s, (ix - px) * s
                out[:, :, iy * s:iy2 * s, ix * s:ix2 * s] = \
                    tile_out[:, :, ty:ty + (iy2 - iy) * s, tx:tx + (ix2 - ix) * s]
        return out

    def close(self) -> None:
        self.model = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def _try_compile(net, in_width, in_height, device, dtype):
    """torch.compile + warm up now, so a missing-Triton failure is caught here and
    falls back to eager (compile errors surface on the first forward, not the call)."""
    try:
        compiled = torch.compile(net)
        dummy = torch.zeros(1, 3, in_height, in_width, device=device,
                            dtype=dtype).contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            compiled(dummy)
        logger.info("torch.compile enabled (upscaler warmed up)")
        return compiled
    except Exception as e:  # noqa: BLE001
        logger.warning("torch.compile unavailable (%s); running uncompiled. "
                       "On Windows: pip install triton-windows.", str(e)[:160])
        return net


def build(factor: int, in_width: int, in_height: int, device_index: int = 0,
          model: str | Path | None = None, fp16: bool = True, tile: int = 0,
          compile_model: bool = False, **_) -> Upscaler | None:
    if model is None:
        raise ValueError(
            "The 'realesrgan' upscaler requires a weights file: pass --upscale-model PATH "
            "(e.g. a RealESRGAN_x4plus.pth)."
        )
    model_path = Path(model)
    if not model_path.is_file():
        raise FileNotFoundError(f"Upscale model not found: {model_path}")

    device = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else "cpu")
    use_fp16 = fp16 and device.type == "cuda"
    dtype = torch.float16 if use_fp16 else torch.float32

    raw = torch.load(str(model_path), map_location="cpu", weights_only=True)
    sd = _normalize(_extract_state_dict(raw))
    arch = _infer_arch(sd)

    net = RRDBNet(num_in_ch=3, num_out_ch=3, **arch)
    net.load_state_dict(sd, strict=True)
    net.eval().to(device)
    if use_fp16:
        net.half()
    if device.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
    if compile_model and device.type == "cuda":
        net = _try_compile(net, in_width, in_height, device, dtype)

    logger.info(
        "realesrgan upscale loaded: %s (native x%d, %d blocks, %d feat) -> requested x%d%s",
        model_path.name, arch["scale"], arch["num_block"], arch["num_feat"], factor,
        f", tile={tile}" if tile else "",
    )
    return RealEsrganUpscaler(net, arch["scale"], factor, device, dtype, tile)

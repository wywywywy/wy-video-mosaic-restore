"""lada FrameRestorer source (mosaic removal stage).

FrameRestorer decodes the input itself and yields restored frames one at a time
as CPU torch tensors (HxWx3 uint8, BGR). We convert to numpy RGB uint8 so this
source is a drop-in for ffmpeg_source in the pipeline.

lada lives as a sibling sub-repo (./lada). We add it to sys.path and point
LADA_MODEL_WEIGHTS_DIR at ./lada/model_weights before importing it. lada is
never modified; we only call its public API (load_models + FrameRestorer).
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterator

import numpy as np

from ..config import RunConfig, LADA_DIR
from ..io.ffprobe import VideoInfo

logger = logging.getLogger("video_restore")


def _ensure_lada_importable(cfg: RunConfig) -> None:
    lada_dir = str(LADA_DIR)
    if lada_dir not in sys.path:
        sys.path.insert(0, lada_dir)
    # ModelFiles reads this at import time, so it must be set before `import lada`.
    os.environ.setdefault("LADA_MODEL_WEIGHTS_DIR", str(cfg.lada_weights_dir))


class LadaSource:
    """Loads models + builds a FrameRestorer. Use frames(); call close() when done."""

    def __init__(self, cfg: RunConfig, info: VideoInfo):
        _ensure_lada_importable(cfg)
        import torch
        from lada import ModelFiles
        from lada.restorationpipeline import load_models
        from lada.restorationpipeline.frame_restorer import FrameRestorer

        self._torch = torch
        self._STOP, self._ErrorMarker = _lada_markers()

        device = torch.device(cfg.device)

        detect_path = _resolve_detection(cfg.detect_model, ModelFiles)
        restore_name, restore_path = _resolve_restoration(cfg.lada_model, ModelFiles)

        logger.info("loading lada models (restore=%s, detect=%s, fp16=%s)",
                    restore_name, cfg.detect_model, cfg.fp16)
        detection_model, restoration_model, pad_mode = load_models(
            device, restore_name, restore_path, None, detect_path,
            cfg.fp16, detect_face_mosaics=False,
        )
        self._restorer = FrameRestorer(
            device, str(cfg.input), cfg.max_clip_length, restore_name,
            detection_model, restoration_model, pad_mode,
        )
        self._started = False

    def frames(self) -> Iterator[np.ndarray]:
        self._restorer.start()
        self._started = True
        for elem in self._restorer:
            if elem is self._STOP or isinstance(elem, self._ErrorMarker):
                raise RuntimeError("lada FrameRestorer stopped prematurely (see logs above)")
            frame_t, _pts = elem
            # CPU torch HxWx3 uint8 BGR -> numpy RGB (contiguous) for the pipeline.
            bgr = frame_t.numpy()
            yield np.ascontiguousarray(bgr[:, :, ::-1])

    def close(self) -> None:
        if self._started:
            try:
                self._restorer.stop()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
            self._started = False


def _lada_markers():
    from lada.utils.threading_utils import STOP_MARKER, ErrorMarker
    return STOP_MARKER, ErrorMarker


def _resolve_detection(name_or_path: str, ModelFiles) -> str:
    mf = ModelFiles.get_detection_model_by_name(name_or_path)
    if mf:
        return mf.path
    if os.path.isfile(name_or_path):
        return name_or_path
    raise FileNotFoundError(
        f"Mosaic detection model not found: '{name_or_path}'. "
        f"Expected a known name (e.g. v4-fast) with weights in "
        f"{os.environ.get('LADA_MODEL_WEIGHTS_DIR')}, or a path to a .pt file."
    )


def _resolve_restoration(name_or_path: str, ModelFiles) -> tuple[str, str]:
    mf = ModelFiles.get_restoration_model_by_name(name_or_path)
    if mf:
        return name_or_path, mf.path
    if os.path.isfile(name_or_path):
        # Custom path: assume basicvsrpp (matches lada CLI behaviour).
        return "basicvsrpp", name_or_path
    raise FileNotFoundError(
        f"Mosaic restoration model not found: '{name_or_path}'. "
        f"Expected a known name (e.g. basicvsrpp-v1.2) with weights in "
        f"{os.environ.get('LADA_MODEL_WEIGHTS_DIR')}, or a path to a .pth file."
    )


def resolve_lada_model_paths(cfg: RunConfig) -> tuple[str, str]:
    """Resolve (detection_path, restoration_path) without loading the models.

    Used by the preflight check. Raises ImportError if the lada sub-repo isn't
    present, or FileNotFoundError if a named model's weights are missing.
    """
    _ensure_lada_importable(cfg)
    from lada import ModelFiles
    detect_path = _resolve_detection(cfg.detect_model, ModelFiles)
    _, restore_path = _resolve_restoration(cfg.lada_model, ModelFiles)
    return detect_path, restore_path


def build_lada_source(cfg: RunConfig, info: VideoInfo) -> LadaSource:
    return LadaSource(cfg, info)

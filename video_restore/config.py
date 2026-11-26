"""Resolved run configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Repo root = parent of the video_restore package directory.
REPO_ROOT = Path(__file__).resolve().parent.parent

# Default locations for vendored sub-repo weights (see SPEC.md "Layout summary").
LADA_DIR = REPO_ROOT / "lada"
LADA_MODEL_WEIGHTS_DIR = LADA_DIR / "model_weights"
RIFE_WEIGHTS_DEFAULT = REPO_ROOT / "rife" / "flownet.pkl"


@dataclass
class RunConfig:
    # I/O
    input: Path
    output: Path

    # Stage factors (1 = skip the stage)
    upscale: int = 2
    upscaler: str = "nvvfx"
    upscale_model: Path | None = None   # weights path for model-based backends (realesrgan)
    upscale_tile: int = 0               # tile size for tiled inference (0 = no tiling)
    compile: bool = False               # torch.compile the upscale model (needs triton)
    rife_multiplier: int = 2
    interpolator: str = "nvvfx"        # rife | nvvfx (NVIDIA VideoFrameGeneration)
    interp_mode: str = "HIGH"          # nvvfx quality mode: LOW | MEDIUM | HIGH

    # Mosaic removal
    skip_mosaic: bool = False
    lada_model: str = "basicvsrpp-v1.2"
    detect_model: str = "v4-fast"
    max_clip_length: int = 180

    # Encoding
    encoder: str = "av1_nvenc"
    encoder_preset: str = "p4"
    encode_cq: int = 24

    # Runtime
    device: str = "cuda"
    fp16: bool = True
    rife_weights: Path = field(default_factory=lambda: RIFE_WEIGHTS_DEFAULT)
    temp_dir: Path | None = None
    dry_run: bool = False
    verbose: bool = False

    @property
    def lada_weights_dir(self) -> Path:
        return LADA_MODEL_WEIGHTS_DIR

    def temp_root(self) -> Path:
        """Directory for the intermediate (audio-less) video file before remux."""
        if self.temp_dir is not None:
            return self.temp_dir
        return self.output.parent

"""Preflight checks for --dry-run: verify the environment can actually run.

Each check is isolated so one failure is reported without masking the others.
A check returns a short status string on success, or raises to signal failure.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .config import RunConfig


def _check_ffmpeg_encoder(cfg: RunConfig) -> str:
    from .io.encoder import ensure_encoder_available
    ensure_encoder_available(cfg.encoder)
    return f"'{cfg.encoder}' available"


def _check_torch(cfg: RunConfig) -> str:
    import torch
    if cfg.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "torch.cuda.is_available() is False -- no CUDA GPU visible. "
                "Check your NVIDIA driver and that torch is the CUDA build."
            )
        return f"torch {torch.__version__}, GPU: {torch.cuda.get_device_name(0)}"
    return f"torch {torch.__version__}, device={cfg.device}"


def _check_lada(cfg: RunConfig) -> str:
    if cfg.skip_mosaic:
        return "disabled (--skip-mosaic)"
    from .sources.lada_source import resolve_lada_model_paths
    detect_path, restore_path = resolve_lada_model_paths(cfg)
    for label, path in (("detection", detect_path), ("restoration", restore_path)):
        if not Path(path).is_file():
            raise FileNotFoundError(f"lada {label} weights not found at {path}")
    return f"detect={Path(detect_path).name}, restore={Path(restore_path).name}"


def _check_upscaler(cfg: RunConfig) -> str:
    if cfg.upscale <= 1:
        return "disabled (--upscale 1)"
    if cfg.upscaler == "realesrgan":
        if cfg.upscale_model is None:
            raise FileNotFoundError(
                "--upscaler realesrgan needs --upscale-model PATH (an ESRGAN .pth)"
            )
        p = Path(cfg.upscale_model)
        if not p.is_file():
            raise FileNotFoundError(f"upscale model not found at {p}")
        return f"realesrgan, weights at {p}"
    return f"'{cfg.upscaler}' (no weights needed)"


def _check_interp(cfg: RunConfig) -> str:
    if cfg.rife_multiplier <= 1:
        return "disabled (--rife-multiplier 1)"
    p = Path(cfg.rife_weights)
    if cfg.interpolator == "nvvfx":
        # Import-only check; load() needs real frame dims and happens at run time.
        # A missing RIFE file isn't fatal here, it only removes the fallback.
        from nvvfx import VideoFrameGeneration  # noqa: F401
        fallback = f"RIFE fallback at {p}" if p.is_file() else "no RIFE fallback (weights missing)"
        return f"'nvvfx' mode {cfg.interp_mode} ({fallback})"
    if not p.is_file():
        raise FileNotFoundError(f"RIFE weights not found at {p}")
    return f"rife, weights at {p}"


_CHECKS = [
    ("ffmpeg encoder", _check_ffmpeg_encoder),
    ("PyTorch / GPU", _check_torch),
    ("mosaic (lada)", _check_lada),
    ("upscaler", _check_upscaler),
    ("interpolation", _check_interp),
]


def preflight_results(cfg: RunConfig) -> list[tuple[str, bool, str]]:
    """Run all checks; return (name, ok, detail-or-error) for each."""
    results = []
    for name, fn in _CHECKS:
        try:
            results.append((name, True, fn(cfg)))
        except Exception as e:  # noqa: BLE001 - report any failure, keep checking
            results.append((name, False, str(e)))
    return results


def run_preflight(cfg: RunConfig, log: logging.Logger) -> bool:
    """Run all checks, print a report, and return True iff everything passed."""
    print("\npreflight checks:")
    results = preflight_results(cfg)
    for name, ok, detail in results:
        tag = "[OK]  " if ok else "[FAIL]"
        print(f"  {tag} {name}: {detail}")
    all_ok = all(ok for _, ok, _ in results)
    print("\nAll checks passed -- ready to run."
          if all_ok else "\nSome checks failed -- see above.")
    return all_ok

"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import RunConfig, RIFE_WEIGHTS_DEFAULT
from .utils.logging import setup_logging


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="video-restore",
        description="Streaming video restoration: mosaic removal -> upscale -> "
                    "frame interpolation -> AV1 encode.",
    )
    p.add_argument("--input", type=Path, required=True, help="Source video (required)")
    p.add_argument("--output", type=Path, default=None,
                   help="Output file (default: <input>_restored.mp4)")

    p.add_argument("--upscale", type=int, choices=[1, 2, 3, 4], default=2,
                   help="Upscale factor (default: 2; 1 = skip stage). nvidia-vfx "
                        "supports up to 4x")
    p.add_argument("--upscaler", type=str, default="nvvfx",
                   help="Upscale backend (default: nvvfx). See "
                        "video_restore/stages/upscalers/ for available backends")
    p.add_argument("--upscale-model", type=Path, default=None,
                   help="Weights path for model-based upscalers (e.g. an ESRGAN "
                        "RealESRGAN_x4plus.pth for --upscaler realesrgan)")
    p.add_argument("--upscale-tile", type=int, default=0,
                   help="Tile size for tiled upscaling to bound VRAM (0 = no tiling)")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile the upscale model for ~15%% more speed. "
                        "Needs triton (triton-windows on Windows) and adds a one-time "
                        "~20s warmup; worth it for long videos")
    p.add_argument("--rife-multiplier", type=int, choices=[1, 2, 4], default=2,
                   help="Frame interpolation factor (default: 2; 1 = skip)")

    p.add_argument("--encode-cq", type=int, default=24,
                   help="AV1 quality, lower = better (default: 24)")
    p.add_argument("--encoder", type=str, default="av1_nvenc",
                   help="Video encoder (default: av1_nvenc; e.g. libsvtav1)")
    p.add_argument("--encoder-preset", type=str, default="p7",
                   help="Encoder speed/quality preset (default: p7 for av1_nvenc)")

    p.add_argument("--lada-model", type=str, default="basicvsrpp-v1.2",
                   help="Mosaic restoration model name or path (default: basicvsrpp-v1.2)")
    p.add_argument("--detect-model", type=str, default="v4-fast",
                   help="Mosaic detection model name or path (default: v4-fast)")
    p.add_argument("--skip-mosaic", action="store_true",
                   help="Skip stage 1 (upscale/interp only)")
    p.add_argument("--max-clip-length", type=int, default=180,
                   help="lada clip buffer length; higher = more temporal stability, "
                        "more memory (default: 180)")

    p.add_argument("--device", type=str, default="cuda",
                   help="Torch device (default: cuda)")
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                   help="Use fp16 for models (default: on)")
    p.add_argument("--rife-weights", type=Path, default=RIFE_WEIGHTS_DEFAULT,
                   help=f"RIFE weights path (default: {RIFE_WEIGHTS_DEFAULT})")

    p.add_argument("--temp-dir", type=Path, default=None,
                   help="Scratch dir for the intermediate video file (default: output dir)")
    p.add_argument("--dry-run", action="store_true",
                   help="Probe input, print plan, do nothing")
    p.add_argument("--verbose", action="store_true",
                   help="Verbose / per-frame timing")
    return p


def _default_output(inp: Path) -> Path:
    return inp.parent / f"{inp.stem}_restored.mp4"


def args_to_config(args: argparse.Namespace) -> RunConfig:
    output = args.output if args.output is not None else _default_output(args.input)
    return RunConfig(
        input=args.input,
        output=output,
        upscale=args.upscale,
        upscaler=args.upscaler,
        upscale_model=args.upscale_model,
        upscale_tile=args.upscale_tile,
        compile=args.compile,
        rife_multiplier=args.rife_multiplier,
        skip_mosaic=args.skip_mosaic,
        lada_model=args.lada_model,
        detect_model=args.detect_model,
        max_clip_length=args.max_clip_length,
        encoder=args.encoder,
        encoder_preset=args.encoder_preset,
        encode_cq=args.encode_cq,
        device=args.device,
        fp16=args.fp16,
        rife_weights=args.rife_weights,
        temp_dir=args.temp_dir,
        dry_run=args.dry_run,
        verbose=args.verbose,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = setup_logging(args.verbose)
    cfg = args_to_config(args)

    # Probe lazily so --help etc. never touch ffprobe.
    from .io.ffprobe import probe_video
    try:
        info = probe_video(cfg.input)
    except (FileNotFoundError, RuntimeError) as e:
        log.error("%s", e)
        return 2

    from . import pipeline
    plan = pipeline.describe_plan(cfg, info)
    print("\n".join(plan))

    if cfg.dry_run:
        from .preflight import run_preflight
        ok = run_preflight(cfg, log)
        print("\n(dry run - nothing executed)")
        return 0 if ok else 1

    try:
        pipeline.run(cfg, info, log)
    except NotImplementedError as e:
        log.error("%s", e)
        return 3
    except KeyboardInterrupt:
        log.warning("interrupted; partial output may be incomplete")
        return 130
    except (RuntimeError, FileNotFoundError) as e:
        log.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

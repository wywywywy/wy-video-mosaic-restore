"""Pipeline orchestration: source -> upscale -> interpolate -> encode -> remux audio.

Stages are added incrementally (see SPEC.md steps). Right now this supports:
  * --dry-run plan description
  * the all-stages-skipped passthrough (decode -> encode) used to validate I/O

lada / nvvfx / RIFE wiring lands in later steps; until then run() raises a clear
NotImplementedError naming the missing stage.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

from tqdm import tqdm

from .config import RunConfig
from .io.ffprobe import VideoInfo
from .io.encoder import (Encoder, ThreadedWriter, build_encoder_args,
                         ensure_encoder_available, output_pix_fmt)
from .io import audio
from .sources import ffmpeg_source
from .utils.color import to_rgb24_bytes


def output_fps(info: VideoInfo, cfg: RunConfig) -> Fraction:
    return info.fps_exact * cfg.rife_multiplier


def _interp_label(cfg: RunConfig) -> str:
    if cfg.interpolator == "nvvfx":
        return f"nvidia-vfx frame generation, mode {cfg.interp_mode}"
    return "RIFE 4.26"


def describe_plan(cfg: RunConfig, info: VideoInfo) -> list[str]:
    out_fps = output_fps(info, cfg)
    out_w = info.width * (cfg.upscale if cfg.upscale > 1 else 1)
    out_h = info.height * (cfg.upscale if cfg.upscale > 1 else 1)
    stages = []
    stages.append("decode (ffmpeg)" if cfg.skip_mosaic else f"mosaic removal (lada {cfg.lada_model} / detect {cfg.detect_model})")
    stages.append(f"upscale x{cfg.upscale} ({cfg.upscaler})" if cfg.upscale > 1 else "upscale: skipped")
    stages.append(f"interpolate x{cfg.rife_multiplier} ({_interp_label(cfg)})" if cfg.rife_multiplier > 1 else "interpolate: skipped")
    enc = " ".join(build_encoder_args(cfg.encoder, cfg.encoder_preset, cfg.encode_cq))
    return [
        f"input        : {info.path}  ({info.width}x{info.height} @ {float(info.fps_exact):.3f}fps, "
        f"{info.frame_count} frames, codec {info.codec_name}, audio={'yes' if info.has_audio else 'no'})",
        f"output       : {cfg.output}  ({out_w}x{out_h} @ {float(out_fps):.3f}fps, "
        f"~{info.frame_count * cfg.rife_multiplier} frames)",
        f"device       : {cfg.device}  fp16={cfg.fp16}",
        "stages       :",
        *[f"  {i+1}. {s}" for i, s in enumerate(stages)],
        f"encoder      : {enc}  -> {out_w}x{out_h} {output_pix_fmt(cfg.encoder)} bt709",
    ]


def _video_only_tmp(cfg: RunConfig) -> Path:
    root = cfg.temp_root()
    root.mkdir(parents=True, exist_ok=True)
    suffix = cfg.output.suffix or ".mkv"
    return root / f"{cfg.output.stem}.video-only{suffix}"


def _device_index(device: str) -> int:
    return int(device.split(":", 1)[1]) if ":" in device else 0


# progress(done, total) is called once per encoded frame. phase(name) is called
# at coarse milestones ("loading", "encoding", "remuxing"). When no progress
# callback is given, a tqdm bar is shown instead (the interactive CLI default).
ProgressFn = Callable[[int, int], None]
PhaseFn = Callable[[str], None]


def run(cfg: RunConfig, info: VideoInfo, log: logging.Logger,
        progress: ProgressFn | None = None, phase: PhaseFn | None = None) -> None:
    def _phase(name: str) -> None:
        if phase is not None:
            phase(name)

    # Validate the encoder up front so we fail in milliseconds, not after
    # loading models and decoding the first frame.
    ensure_encoder_available(cfg.encoder)
    _phase("loading")

    # --- Stage 1: source (RGB uint8 frames) ---
    lada_src = None
    source_gen = None  # the ffmpeg decode generator, kept so we can close it on exit
    if cfg.skip_mosaic:
        source_gen = ffmpeg_source.decode_frames(info.path, info.width, info.height)
        frames = source_gen
    else:
        from .sources.lada_source import build_lada_source
        lada_src = build_lada_source(cfg, info)
        frames = lada_src.frames()

    out_w, out_h = info.width, info.height
    total = info.frame_count
    upscaler = None
    interp = None

    # --- Stage 2: build upscaler (may degrade to None -> upscale-off) ---
    if cfg.upscale > 1:
        from .stages.upscalers import build_upscaler
        upscaler = build_upscaler(cfg.upscaler, cfg.upscale, info.width,
                                  info.height, _device_index(cfg.device),
                                  model=cfg.upscale_model, fp16=cfg.fp16,
                                  tile=cfg.upscale_tile, compile_model=cfg.compile)

    use_rife = cfg.rife_multiplier > 1
    need_tensor = (upscaler is not None) or use_rife

    tmp = _video_only_tmp(cfg)
    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    encode_done = False

    try:
        if need_tensor:
            import torch
            from .stages.rife import frame_to_tensor, tensor_to_rgb_uint8

            device = torch.device(cfg.device)
            stream = (frame_to_tensor(f, device) for f in frames)

            if upscaler is not None:
                out_w, out_h = info.width * cfg.upscale, info.height * cfg.upscale
                stream = (upscaler(t) for t in stream)

            if use_rife:
                if cfg.interpolator == "nvvfx":
                    from .stages import nvvfx_interp
                    interp = nvvfx_interp.build(out_w, out_h, _device_index(cfg.device),
                                                cfg.interp_mode)
                    if interp is None:
                        log.warning("falling back to RIFE 4.26 for interpolation")
                if interp is None:
                    from .stages.rife import RifeInterpolator
                    log.info("loading RIFE 4.26 (%s, fp16=%s)", cfg.rife_weights, cfg.fp16)
                    interp = RifeInterpolator(cfg.rife_weights, cfg.device, cfg.fp16)
                stream = interp.stream(stream, cfg.rife_multiplier)
                total = info.frame_count * cfg.rife_multiplier

            frames = (tensor_to_rgb_uint8(t) for t in stream)

        _phase("encoding")
        # --- Stage 4: encode ---
        # The encoder write runs on its own thread so the blocking pipe I/O
        # overlaps GPU compute (see ThreadedWriter).
        with Encoder(tmp, out_w, out_h, output_fps(info, cfg),
                     encoder=cfg.encoder, preset=cfg.encoder_preset,
                     cq=cfg.encode_cq, verbose=cfg.verbose) as enc:
            writer = ThreadedWriter(enc)
            try:
                if progress is None:
                    for frame in tqdm(frames, total=total, unit="f"):
                        writer.write(to_rgb24_bytes(frame))
                else:
                    progress(0, total)
                    for i, frame in enumerate(frames, 1):
                        writer.write(to_rgb24_bytes(frame))
                        progress(i, total)
            finally:
                writer.close()
        encode_done = True
    except KeyboardInterrupt:
        log.warning("interrupted; cleaning up partial output")
        raise
    finally:
        # Closing the decode generator runs its finally (terminates the ffmpeg
        # decode subprocess) promptly instead of leaving it to GC -> no orphans
        # on early exit / Ctrl-C.
        if source_gen is not None:
            source_gen.close()
        if upscaler is not None:
            upscaler.close()
        if interp is not None and hasattr(interp, "close"):
            interp.close()
        if lada_src is not None:
            lada_src.close()
        if not encode_done:
            tmp.unlink(missing_ok=True)

    # --- remux audio ---
    _phase("remuxing")
    log.info("video encoded -> %s; remuxing audio", tmp.name)
    audio.finalize_output(tmp, info.path, cfg.output, info.has_audio)
    elapsed = time.time() - start
    size_mb = cfg.output.stat().st_size / (1024 * 1024)
    log.info("done -> %s (%.1f MB, %.1fs)", cfg.output, size_mb, elapsed)

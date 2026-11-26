"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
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
    p.add_argument("--interpolator", type=str, choices=["rife", "nvvfx"], default="nvvfx",
                   help="Interpolation backend: nvvfx (NVIDIA VideoFrameGeneration, "
                        "default; RTX only, falls back to RIFE if it fails to load) "
                        "or rife (RIFE 4.26)")
    p.add_argument("--interp-mode", type=str, choices=["LOW", "MEDIUM", "HIGH"],
                   default="HIGH", help="nvvfx interpolation quality mode (default: HIGH)")

    p.add_argument("--encode-cq", type=int, default=24,
                   help="AV1 quality, lower = better (default: 24)")
    p.add_argument("--encoder", type=str, default="av1_nvenc",
                   help="Video encoder (default: av1_nvenc; e.g. libsvtav1)")
    p.add_argument("--encoder-preset", type=str, default="p4",
                   help="Encoder speed/quality preset (default: p4 for av1_nvenc)")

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

    g = p.add_argument_group("preview / machine interface")
    g.add_argument("--clip-start", type=float, default=None, metavar="SECONDS",
                   help="Process only a short clip starting here (preview mode). "
                        "Default output becomes <input>_preview.mp4")
    g.add_argument("--clip-duration", type=float, default=2.0, metavar="SECONDS",
                   help="Clip length for --clip-start (default: 2)")
    g.add_argument("--progress-json", action="store_true",
                   help="Emit JSON-lines events (probe/plan/preflight/progress/"
                        "done/error) on stdout instead of a progress bar")
    g.add_argument("--cancel-file", type=Path, default=None, metavar="PATH",
                   help="Cancel cleanly as soon as this file exists (used by the GUI)")
    g.add_argument("--parent-pid", type=int, default=None, metavar="PID",
                   help="Cancel cleanly if this process exits (used by the GUI, so a "
                        "crashed GUI does not leave a job holding the GPU)")
    return p


def _default_output(inp: Path, preview: bool = False) -> Path:
    return inp.parent / f"{inp.stem}_{'preview' if preview else 'restored'}.mp4"


def args_to_config(args: argparse.Namespace) -> RunConfig:
    output = (args.output if args.output is not None
              else _default_output(args.input, preview=args.clip_start is not None))
    return RunConfig(
        input=args.input,
        output=output,
        upscale=args.upscale,
        upscaler=args.upscaler,
        upscale_model=args.upscale_model,
        upscale_tile=args.upscale_tile,
        compile=args.compile,
        rife_multiplier=args.rife_multiplier,
        interpolator=args.interpolator,
        interp_mode=args.interp_mode,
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


class _Events:
    """JSON-lines event writer for --progress-json (no-op when disabled)."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._last_progress = 0.0
        self._start = time.monotonic()
        self._rate_window: list[tuple[float, int]] = []

    def emit(self, event: str, **fields) -> None:
        if not self.enabled:
            return
        sys.stdout.write(json.dumps({"event": event, **fields}, default=str) + "\n")
        sys.stdout.flush()

    def phase(self, name: str) -> None:
        self.emit("phase", name=name)

    def progress(self, done: int, total: int) -> None:
        now = time.monotonic()
        if done < total and done > 0 and now - self._last_progress < 0.5:
            return
        self._last_progress = now
        # Rolling ~10s rate window so the ETA tracks the current speed.
        self._rate_window.append((now, done))
        while len(self._rate_window) > 2 and now - self._rate_window[0][0] > 10:
            self._rate_window.pop(0)
        t0, d0 = self._rate_window[0]
        fps = (done - d0) / (now - t0) if now > t0 else 0.0
        eta = (total - done) / fps if fps > 0 and total else None
        self.emit("progress", done=done, total=total, fps=round(fps, 2),
                  eta=None if eta is None else round(eta, 1),
                  elapsed=round(now - self._start, 1))


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    import os
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _start_cancel_watcher(cancel_file: Path | None, parent_pid: int | None, log) -> None:
    """Poll for a cancel request and raise KeyboardInterrupt in the main thread,
    so the pipeline's normal cleanup (subprocess shutdown, temp removal) runs.

    Polling (not a blocking stdin read) on purpose: on Windows a thread parked
    in a synchronous read on a stdin pipe deadlocks DLL loading (numpy/torch
    imports hang) in the main thread.
    """
    import _thread

    def watch():
        while True:
            time.sleep(0.5)
            if cancel_file is not None and cancel_file.exists():
                log.warning("cancel requested")
                break
            if parent_pid is not None and not _pid_alive(parent_pid):
                log.warning("parent process %d exited; cancelling", parent_pid)
                break
        _thread.interrupt_main()

    threading.Thread(target=watch, name="cancel-watcher", daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = setup_logging(args.verbose)
    cfg = args_to_config(args)
    ev = _Events(args.progress_json)
    if args.cancel_file is not None or args.parent_pid is not None:
        _start_cancel_watcher(args.cancel_file, args.parent_pid, log)
    try:
        return _main(args, cfg, log, ev)
    except KeyboardInterrupt:
        # Cancel landed outside the pipeline (probe, imports, model load).
        log.warning("interrupted")
        ev.emit("cancelled")
        return 130


def _main(args: argparse.Namespace, cfg: RunConfig, log, ev: _Events) -> int:
    def fail(code: int, msg: str) -> int:
        log.error("%s", msg)
        ev.emit("error", message=msg, code=code)
        return code

    # Probe lazily so --help etc. never touch ffprobe.
    from .io.ffprobe import probe_video
    try:
        info = probe_video(cfg.input)
    except (FileNotFoundError, RuntimeError) as e:
        return fail(2, str(e))
    ev.emit("probe", width=info.width, height=info.height, fps=float(info.fps_exact),
            frames=info.frame_count, duration=info.duration, codec=info.codec_name,
            audio=info.has_audio)

    from . import pipeline
    plan = pipeline.describe_plan(cfg, info)
    if ev.enabled:
        ev.emit("plan", lines=plan)
    else:
        print("\n".join(plan))

    if cfg.dry_run:
        if ev.enabled:
            from .preflight import preflight_results
            results = preflight_results(cfg)
            ok = all(r[1] for r in results)
            ev.emit("preflight", ok=ok,
                    checks=[{"name": n, "ok": o, "detail": d} for n, o, d in results])
        else:
            from .preflight import run_preflight
            ok = run_preflight(cfg, log)
            print("\n(dry run - nothing executed)")
        return 0 if ok else 1

    clip: Path | None = None
    try:
        if args.clip_start is not None:
            from .io.clip import extract_clip
            ev.phase("extracting clip")
            clip = cfg.temp_root() / f"{cfg.output.stem}.clip.mkv"
            log.info("extracting %.2fs clip at %.2fs -> %s",
                     args.clip_duration, args.clip_start, clip.name)
            extract_clip(cfg.input, clip, args.clip_start, args.clip_duration)
            info = probe_video(clip)
            cfg.input = clip

        pipeline.run(cfg, info, log,
                     progress=ev.progress if ev.enabled else None,
                     phase=ev.phase if ev.enabled else None)
    except NotImplementedError as e:
        return fail(3, str(e))
    except KeyboardInterrupt:
        log.warning("interrupted; partial output may be incomplete")
        ev.emit("cancelled")
        return 130
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        return fail(1, str(e))
    except Exception as e:  # noqa: BLE001 - surface anything else to the GUI too
        log.exception("unexpected error")
        return fail(1, f"{type(e).__name__}: {e}")
    finally:
        if clip is not None:
            clip.unlink(missing_ok=True)

    ev.emit("done", output=str(cfg.output),
            size_mb=round(cfg.output.stat().st_size / (1024 * 1024), 2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

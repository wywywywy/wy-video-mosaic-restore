"""Short-clip extraction for previews (--clip-start / --clip-duration).

The clip is cut with an accurate (decoding) seek and re-encoded losslessly with
FFV1 into Matroska, so the preview sees exactly the source pixels. The whole
pipeline (lada included, which decodes its input itself) then runs on that
clip unchanged.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def _ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg not found on PATH.")
    return exe


def extract_clip(src: Path, dst: Path, start: float, duration: float) -> Path:
    """Write `duration` seconds of `src` starting at `start` to `dst` (.mkv)."""
    if duration <= 0:
        raise ValueError("clip duration must be > 0")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _ffmpeg_bin(), "-y", "-v", "error",
        "-ss", f"{max(0.0, start):.3f}",
        "-i", str(src),
        "-t", f"{duration:.3f}",
        "-map", "0:v:0", "-map", "0:a:0?",
        "-c:v", "ffv1", "-c:a", "copy",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg clip extraction failed (code {proc.returncode}):\n"
            + proc.stderr.decode(errors="replace")
        )
    return dst

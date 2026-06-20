"""Audio remux: copy the original audio track into the freshly-encoded video.

Frame interpolation changes the video frame rate but NOT the wall-clock duration,
so the original audio lines up without resampling. We stream-copy audio (-c:a copy)
and keep the already-encoded video as-is (-c:v copy) -> no second video encode.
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


def mux_audio(video_only: Path, original_source: Path, output: Path) -> None:
    """Combine encoded (audio-less) video with the source's original audio."""
    cmd = [
        _ffmpeg_bin(), "-y",
        "-i", str(video_only),       # 0: our encoded video
        "-i", str(original_source),  # 1: original (for its audio)
        "-map", "0:v:0",
        "-map", "1:a:0?",            # '?' -> tolerate sources with no audio
        "-c:v", "copy",
        "-c:a", "copy",
        "-shortest",
        str(output),
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio mux failed (code {proc.returncode}):\n"
            + proc.stderr.decode(errors="replace")
        )


def finalize_output(video_only: Path, original_source: Path, output: Path, has_audio: bool) -> None:
    """If the source has audio, remux it; otherwise just move the video into place."""
    if has_audio:
        mux_audio(video_only, original_source, output)
        video_only.unlink(missing_ok=True)
    else:
        if video_only.resolve() != output.resolve():
            shutil.move(str(video_only), str(output))

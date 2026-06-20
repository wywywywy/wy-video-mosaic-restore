"""ffprobe-based video probing. Self-contained (no lada dependency) so the
--skip-mosaic path works without importing lada.

Field semantics mirror lada.utils.VideoMetadata so values line up with what
lada's FrameRestorer uses internally (fps_exact, time_base).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps_exact: Fraction      # from r_frame_rate
    frame_count: int
    duration: float
    time_base: Fraction
    codec_name: str
    has_audio: bool


def _ffprobe_bin() -> str:
    exe = shutil.which("ffprobe")
    if not exe:
        raise FileNotFoundError(
            "ffprobe not found on PATH. Install ffmpeg and ensure it is on PATH."
        )
    return exe


def _run_ffprobe(args: list[str]) -> dict:
    cmd = [_ffprobe_bin(), "-v", "quiet", "-print_format", "json", *args]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed (code {proc.returncode}): {proc.stderr.decode(errors='replace').strip()}"
        )
    return json.loads(proc.stdout)


def probe_video(path: str | Path) -> VideoInfo:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input video not found: {path}")

    vid = _run_ffprobe(
        ["-select_streams", "v", "-show_streams", "-show_format", str(path)]
    )
    if not vid.get("streams"):
        raise RuntimeError(f"No video stream found in {path}")
    stream = vid["streams"][0]
    fmt = vid.get("format", {})

    num, den = (int(x) for x in stream["r_frame_rate"].split("/"))
    fps_exact = Fraction(num, den)

    tb_num, tb_den = (int(x) for x in stream["time_base"].split("/"))
    time_base = Fraction(tb_num, tb_den)

    frame_count = stream.get("nb_frames")
    if not frame_count or int(frame_count) <= 0:
        frame_count = _count_frames_fallback(path)
    frame_count = int(frame_count)

    duration = float(stream.get("duration", fmt.get("duration", 0.0)) or 0.0)

    # Separate probe for audio presence.
    aud = _run_ffprobe(["-select_streams", "a", "-show_streams", str(path)])
    has_audio = bool(aud.get("streams"))

    return VideoInfo(
        path=path,
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps_exact=fps_exact,
        frame_count=frame_count,
        duration=duration,
        time_base=time_base,
        codec_name=stream.get("codec_name", "unknown"),
        has_audio=has_audio,
    )


def _count_frames_fallback(path: Path) -> int:
    """Last resort when ffprobe reports no nb_frames: count packets."""
    data = _run_ffprobe(
        ["-select_streams", "v", "-count_packets", "-show_entries",
         "stream=nb_read_packets", str(path)]
    )
    streams = data.get("streams") or [{}]
    return int(streams[0].get("nb_read_packets", 0) or 0)

"""ffmpeg decode generator for the --skip-mosaic path.

Yields raw RGB frames (HxWx3 uint8 numpy, RGB order) one at a time by reading
ffmpeg's rawvideo stdout. Constant memory: one frame buffered at a time.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np


def _ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg not found on PATH.")
    return exe


def decode_frames(path: str | Path, width: int, height: int) -> Iterator[np.ndarray]:
    """Decode `path` to a stream of HxWx3 uint8 RGB frames."""
    frame_bytes = width * height * 3
    cmd = [
        _ffmpeg_bin(),
        "-i", str(path),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=frame_bytes,
    )
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.wait()

"""ffmpeg rawvideo->encoder subprocess wrapper.

Frames are pushed as packed rgb24 (HxWx3 uint8, RGB) to ffmpeg's stdin; ffmpeg
encodes to a **video-only** file. Audio is remuxed in a separate pass afterwards
(see io.audio), keeping the design to a single video encode.
"""

from __future__ import annotations

import queue
import re
import shutil
import subprocess
import tempfile
import threading
from fractions import Fraction
from pathlib import Path


def _ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError(
            "ffmpeg not found on PATH. Install ffmpeg and ensure it is on PATH."
        )
    return exe


def build_encoder_args(encoder: str, preset: str, cq: int) -> list[str]:
    """Per-encoder output args. nvenc uses -cq; software AV1 uses -crf."""
    if encoder == "av1_nvenc":
        return ["-c:v", "av1_nvenc", "-preset", preset, "-tune", "hq", "-cq", str(cq)]
    if encoder == "libsvtav1":
        # SVT presets are integers; map a sane default if a p-preset leaks in.
        svt_preset = preset if preset.isdigit() else "4"
        return ["-c:v", "libsvtav1", "-preset", svt_preset, "-crf", str(cq)]
    if encoder == "libaom-av1":
        # libaom needs -b:v 0 for true constant-quality CRF; -cpu-used 0..8 = speed.
        cpu_used = preset if preset.isdigit() else "4"
        return ["-c:v", "libaom-av1", "-crf", str(cq), "-b:v", "0", "-cpu-used", cpu_used]
    # Generic fallback: assume a CRF-style encoder.
    return ["-c:v", encoder, "-crf", str(cq)]


# 10-bit output for the AV1 encoders (less banding, near-free in size/speed).
# nvenc takes p010le; the software encoders take planar yuv420p10le. Unknown
# encoders stay 8-bit since we can't know what they accept.
_PIX_FMT = {"av1_nvenc": "p010le", "libsvtav1": "yuv420p10le", "libaom-av1": "yuv420p10le"}


def output_pix_fmt(encoder: str) -> str:
    return _PIX_FMT.get(encoder, "yuv420p")


def build_color_args(encoder: str) -> list[str]:
    """RGB->YUV with the BT.709 matrix (swscale defaults to BT.601) in limited
    range, and tag the stream so players don't have to guess."""
    pix_fmt = output_pix_fmt(encoder)
    return [
        "-vf", (f"scale=out_color_matrix=bt709:out_range=tv,format={pix_fmt},"
                "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"),
        "-pix_fmt", pix_fmt,
        "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv",
    ]


def _list_encoders() -> dict[str, str]:
    """Map encoder name -> 6-char flag string (first char 'V'=video, 'A'=audio)."""
    proc = subprocess.run([_ffmpeg_bin(), "-hide_banner", "-encoders"],
                          capture_output=True, text=True)
    return {name: flags for flags, name in
            re.findall(r"^\s*([A-Z.]{6})\s+(\S+)", proc.stdout, re.M)}


def available_encoders() -> set[str]:
    """Names of encoders in the current ffmpeg build."""
    return set(_list_encoders())


def ensure_encoder_available(encoder: str) -> None:
    """Fail fast (before the pipeline runs) if the encoder isn't in this ffmpeg build."""
    encoders = _list_encoders()
    if encoder not in encoders:
        av1 = sorted(n for n, flags in encoders.items()
                     if "av1" in n.lower() and flags[0] == "V")
        raise RuntimeError(
            f"Encoder '{encoder}' is not available in your ffmpeg build. "
            f"Available AV1 encoders: {', '.join(av1) or 'none'}. "
            f"Install an ffmpeg build that includes it, or pick one of the above."
        )


class Encoder:
    """Streaming encoder. Use as a context manager; call write() per frame."""

    def __init__(
        self,
        out_path: str | Path,
        width: int,
        height: int,
        fps: Fraction | float,
        encoder: str = "av1_nvenc",
        preset: str = "p4",
        cq: int = 24,
        verbose: bool = False,
    ):
        self.out_path = Path(out_path)
        self.width = width
        self.height = height
        self.fps = fps
        self.encoder = encoder
        self.preset = preset
        self.cq = cq
        self.verbose = verbose
        self._proc: subprocess.Popen | None = None
        self._stderr_file = None

    def _rate_str(self) -> str:
        if isinstance(self.fps, Fraction):
            return f"{self.fps.numerator}/{self.fps.denominator}"
        return str(self.fps)

    def __enter__(self) -> "Encoder":
        rate = self._rate_str()
        cmd = [
            _ffmpeg_bin(), "-y",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}",
            "-r", rate,
            "-i", "-",
            *build_color_args(self.encoder),
            *build_encoder_args(self.encoder, self.preset, self.cq),
            "-r", rate,
            str(self.out_path),
        ]
        if self.verbose:
            print("encoder cmd:", " ".join(cmd))
        self._stderr_file = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_file,
        )
        return self

    def write(self, rgb24_bytes: bytes) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write(rgb24_bytes)
        except (BrokenPipeError, OSError):
            # ffmpeg exited early and closed the pipe. On Windows a dead pipe
            # surfaces as OSError(EINVAL) rather than BrokenPipeError.
            self._proc.wait(timeout=10)
            raise RuntimeError(
                "ffmpeg encoder exited early:\n" + self._read_stderr()
            ) from None

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait()
            if exc_type is None and self._proc.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg encoder failed (code {self._proc.returncode}):\n"
                    + self._read_stderr()
                )
        finally:
            if self._stderr_file is not None:
                self._stderr_file.close()
            self._proc = None

    def _read_stderr(self) -> str:
        if self._stderr_file is None:
            return ""
        try:
            self._stderr_file.seek(0)
            return self._stderr_file.read().decode(errors="replace")
        except Exception:
            return ""


class ThreadedWriter:
    """Runs Encoder.write on a background thread so GPU compute overlaps the
    blocking ~9MB/frame pipe write to ffmpeg.

    The bounded queue provides backpressure: if the encoder can't keep up, the
    producer blocks instead of growing memory. Errors from the writer thread are
    re-raised to the producer on the next write()/close().
    """

    _SENTINEL = object()

    def __init__(self, encoder: Encoder, max_queued: int = 4):
        self._encoder = encoder
        self._q: queue.Queue = queue.Queue(maxsize=max_queued)
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="encoder-writer", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is self._SENTINEL:
                break
            try:
                self._encoder.write(item)
            except BaseException as e:  # noqa: BLE001 - propagated to producer
                self._error = e
                self._drain()
                break

    def _drain(self) -> None:
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass

    def write(self, data: bytes) -> None:
        if self._error is not None:
            raise self._error
        while True:
            try:
                self._q.put(data, timeout=0.5)
                return
            except queue.Full:
                if self._error is not None:
                    raise self._error

    def close(self) -> None:
        self._q.put(self._SENTINEL)
        self._thread.join()
        if self._error is not None:
            raise self._error

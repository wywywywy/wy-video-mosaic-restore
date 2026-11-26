"""Lightweight helpers the GUI runs in-process (no torch): frame grabs,
environment discovery, GPU stats, opening folders."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PySide6.QtGui import QImage

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".wmv", ".m4v", ".webm", ".ts",
              ".m2ts", ".mpg", ".mpeg", ".flv"}

KNOWN_ENCODERS = ["av1_nvenc", "libsvtav1", "libaom-av1"]


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW, **kw)


def grab_frame(path: Path, t: float) -> QImage | None:
    """Decode the frame at `t` seconds (accurate seek) as a QImage."""
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    proc = _run([exe, "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(path),
                 "-frames:v", "1", "-f", "image2pipe", "-c:v", "bmp", "-"])
    if proc.returncode != 0 or not proc.stdout:
        return None
    img = QImage.fromData(proc.stdout, "BMP")
    return None if img.isNull() else img


def available_encoders() -> list[str]:
    """AV1-capable video encoders in this ffmpeg build, known ones first."""
    try:
        from ..io.encoder import _list_encoders
        enc = _list_encoders()
    except Exception:  # noqa: BLE001 - ffmpeg missing etc: show known list
        return list(KNOWN_ENCODERS)
    av1 = [n for n, flags in enc.items() if "av1" in n.lower() and flags[0] == "V"]
    known = [e for e in KNOWN_ENCODERS if e in av1]
    return known + sorted(set(av1) - set(known)) or list(KNOWN_ENCODERS)


def lada_models() -> tuple[list[str], list[str]]:
    """(detection names, restoration names) whose weights are installed."""
    try:
        from ..config import LADA_DIR, LADA_MODEL_WEIGHTS_DIR
        if str(LADA_DIR) not in sys.path:
            sys.path.insert(0, str(LADA_DIR))
        os.environ.setdefault("LADA_MODEL_WEIGHTS_DIR", str(LADA_MODEL_WEIGHTS_DIR))
        from lada import ModelFiles
        return ([m.name for m in ModelFiles.get_detection_models()],
                [m.name for m in ModelFiles.get_restoration_models()])
    except Exception:  # noqa: BLE001 - lada not cloned yet: free-text entry still works
        return [], []


def triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


def gpu_stats() -> str | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    proc = _run([exe, "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader,nounits"], text=True, timeout=5)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        util, used, total, temp = (x.strip() for x in proc.stdout.splitlines()[0].split(","))
        return (f"GPU {util}% · VRAM {int(used) / 1024:.1f}/{int(total) / 1024:.1f} GB"
                f" · {temp}°C")
    except ValueError:
        return None


def reveal(path: Path) -> None:
    """Open the containing folder, selecting the file where supported."""
    if sys.platform == "win32":
        if path.exists():
            subprocess.Popen(["explorer", "/select,", str(path)])
        else:
            os.startfile(str(path.parent))  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(path.parent if path.is_file() else path)])


def open_file(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(path)])

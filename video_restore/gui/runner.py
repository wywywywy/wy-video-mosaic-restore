"""Child-process driver for `python -m video_restore.cli --progress-json`."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from ..config import REPO_ROOT

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
KILL_GRACE_MS = 20_000  # clean cancel normally takes a few seconds


def python_exe() -> str:
    exe = Path(sys.executable)
    # Under pythonw (no console) prefer python.exe so child stdio pipes behave.
    if exe.name.lower() == "pythonw.exe":
        alt = exe.with_name("python.exe")
        if alt.is_file():
            return str(alt)
    return str(exe)


def kill_tree(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, creationflags=_NO_WINDOW)
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


class CliProcess(QObject):
    """One CLI invocation. Emits parsed JSON events and raw log lines.

    Signals are emitted from reader threads; Qt queues them to the GUI thread.
    """

    event = Signal(dict)
    log_line = Signal(str)
    finished = Signal(int)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._proc: subprocess.Popen | None = None
        self._cancel_file: Path | None = None
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._hard_kill)
        self.cancel_requested = False

    @property
    def running(self) -> bool:
        return self._proc is not None

    def start(self, args: list[str]) -> None:
        assert self._proc is None, "already running"
        fd, name = tempfile.mkstemp(prefix="vr-cancel-", suffix=".flag")
        os.close(fd)
        os.unlink(name)  # the flag's *existence* means cancel
        self._cancel_file = Path(name)
        self.cancel_requested = False
        cmd = [python_exe(), "-m", "video_restore.cli", *args, "--progress-json",
               "--cancel-file", name, "--parent-pid", str(os.getpid())]
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        kw = {"creationflags": _NO_WINDOW} if sys.platform == "win32" else {"start_new_session": True}
        self.log_line.emit("$ " + subprocess.list2cmdline(cmd))
        self._proc = subprocess.Popen(
            cmd, cwd=str(REPO_ROOT), env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1, **kw,
        )
        proc = self._proc
        readers = [
            threading.Thread(target=self._read, args=(proc.stdout, True), daemon=True),
            threading.Thread(target=self._read, args=(proc.stderr, False), daemon=True),
        ]
        for t in readers:
            t.start()
        threading.Thread(target=self._wait, args=(proc, readers), daemon=True).start()

    def _read(self, stream, parse: bool) -> None:
        for line in stream:
            line = line.rstrip("\r\n")
            if not line:
                continue
            if parse and line.startswith("{"):
                try:
                    self.event.emit(json.loads(line))
                    continue
                except ValueError:
                    pass
            self.log_line.emit(line)

    def _wait(self, proc: subprocess.Popen, readers: list[threading.Thread]) -> None:
        code = proc.wait()
        for t in readers:
            t.join(timeout=5)
        self.finished.emit(code)

    def on_finished_cleanup(self) -> None:
        """Called by owners after `finished` to reset state."""
        self._kill_timer.stop()
        if self._cancel_file is not None:
            self._cancel_file.unlink(missing_ok=True)
        self._cancel_file = None
        self._proc = None

    def cancel(self) -> None:
        if self._proc is None or self._cancel_file is None:
            return
        self.cancel_requested = True
        self._cancel_file.touch()
        self._kill_timer.start(KILL_GRACE_MS)

    def _hard_kill(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self.log_line.emit("clean cancel timed out; killing process tree")
            kill_tree(self._proc.pid)

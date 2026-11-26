"""Job queue: table model, progress delegate and the sequential runner."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QObject, Qt, Signal
from PySide6.QtWidgets import QApplication, QStyle, QStyledItemDelegate, QStyleOptionProgressBar

from ..io.ffprobe import probe_video
from .model import Job, Status, default_output, settings_summary, settings_to_args
from .runner import CliProcess
from .settings_form import Env, validate


def fmt_duration(sec: float | None) -> str:
    if sec is None:
        return ""
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def exit_code_text(code: int) -> str:
    known = {1: "failed", 2: "could not read the input", 3: "stage not implemented",
             130: "cancelled"}
    if code in known:
        return known[code]
    if code < 0 or code > 255:
        u = code & 0xFFFFFFFF
        name = {0xC0000005: "access violation", 0xC0000409: "stack buffer overrun",
                0xC00000FD: "stack overflow", 0xE06D7363: "C++ exception"}.get(u, "")
        return f"crashed (exit 0x{u:08X}{', ' + name if name else ''})"
    return f"exited with code {code}"


class _Bridge(QObject):
    probed = Signal(int, object, str)  # job id, VideoInfo|None, error


class QueueController(QObject):
    job_changed = Signal(object)          # Job
    job_log = Signal(object, str)         # Job, line
    jobs_reset = Signal()
    state_changed = Signal()
    queue_finished = Signal(int, int)     # done, failed

    def __init__(self, env: Env, parent: QObject | None = None):
        super().__init__(parent)
        self.env = env
        self.jobs: list[Job] = []
        self.active = False
        self.current: Job | None = None
        self._stage = ""                  # "check" | "run"
        self._skip_requested = False
        self._run_counts = [0, 0]
        self.proc = CliProcess(self)
        self.proc.event.connect(self._on_event)
        self.proc.log_line.connect(self._on_log)
        self.proc.finished.connect(self._on_finished)
        self.check_proc = CliProcess(self)    # ad-hoc "Run checks"
        self._check_job: Job | None = None
        self.check_proc.event.connect(self._on_check_event)
        self.check_proc.log_line.connect(lambda l: self._check_job and self._log(self._check_job, l))
        self.check_proc.finished.connect(self._on_check_finished)
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._bridge = _Bridge()
        self._bridge.probed.connect(self._on_probed)

    # ------------------------------------------------------------ job editing
    def by_id(self, job_id: int) -> Job | None:
        return next((j for j in self.jobs if j.id == job_id), None)

    def outputs_except(self, job: Job | None) -> set[Path]:
        return {j.output for j in self.jobs if j is not job and j.status != Status.DONE}

    def _unique_output(self, inp: Path) -> Path:
        out = default_output(inp)
        taken = {j.output for j in self.jobs}
        n = 2
        while out in taken:
            out = inp.parent / f"{inp.stem}_restored_{n}.mp4"
            n += 1
        return out

    def add_files(self, paths: list[Path], settings: dict) -> list[Job]:
        added = []
        for p in paths:
            job = Job(p, self._unique_output(p), dict(settings))
            self.jobs.append(job)
            added.append(job)
            self._probe(job)
        self.jobs_reset.emit()
        return added

    def restore(self, jobs: list[Job]) -> None:
        self.jobs.extend(jobs)
        for j in jobs:
            self._probe(j)
        self.jobs_reset.emit()

    def _probe(self, job: Job) -> None:
        def work(jid=job.id, path=job.input):
            try:
                self._bridge.probed.emit(jid, probe_video(path), "")
            except Exception as e:  # noqa: BLE001
                self._bridge.probed.emit(jid, None, str(e))
        self._pool.submit(work)

    def _on_probed(self, job_id: int, info, err: str) -> None:
        job = self.by_id(job_id)
        if job is None:
            return
        job.info, job.probe_error = info, (err or None)
        self.job_changed.emit(job)

    def remove(self, jobs: list[Job]) -> None:
        for j in jobs:
            if not j.status.active and j in self.jobs:
                self.jobs.remove(j)
        self.jobs_reset.emit()

    def clear_finished(self) -> None:
        self.jobs = [j for j in self.jobs if j.status != Status.DONE]
        self.jobs_reset.emit()

    def move(self, job: Job, delta: int) -> None:
        i = self.jobs.index(job)
        k = max(0, min(len(self.jobs) - 1, i + delta))
        if k != i:
            self.jobs.insert(k, self.jobs.pop(i))
            self.jobs_reset.emit()

    def reset_to_pending(self, jobs: list[Job]) -> None:
        for j in jobs:
            if j.status in (Status.FAILED, Status.CANCELLED, Status.DONE):
                j.status = Status.PENDING
                j.reset_progress()
                self.job_changed.emit(j)
        self.state_changed.emit()

    def update_settings(self, job: Job, settings: dict, output: Path | None = None) -> None:
        if not job.status.editable:
            return
        job.settings = dict(settings)
        if output is not None:
            job.output = output
        self.job_changed.emit(job)

    def job_issues(self, job: Job) -> tuple[list[str], list[str]]:
        errors, warns = validate(job.settings, job.input, job.output, self.env,
                                 self.outputs_except(job))
        if job.probe_error:
            errors.insert(0, job.probe_error)
        return errors, warns

    # --------------------------------------------------------------- running
    @property
    def busy(self) -> bool:
        return self.proc.running

    def pending_count(self) -> int:
        return sum(1 for j in self.jobs if j.status == Status.PENDING)

    def start(self) -> None:
        if self.active:
            return
        self.active = True
        self._run_counts = [0, 0]
        self.state_changed.emit()
        self._next()

    def stop(self) -> None:
        """Cancel the current job and halt the queue."""
        self.active = False
        if self.proc.running:
            self.proc.cancel()
        self.state_changed.emit()

    def skip_current(self) -> None:
        """Cancel the current job; the queue carries on with the next one."""
        if self.proc.running:
            self._skip_requested = True
            self.proc.cancel()

    def _next(self) -> None:
        if not self.active or self.proc.running:
            return
        for job in self.jobs:
            if job.status != Status.PENDING:
                continue
            errors, _ = self.job_issues(job)
            if errors:
                self._finish(job, Status.FAILED, "; ".join(errors))
                continue
            self._begin(job)
            return
        self.active = False
        self.current = None
        self.state_changed.emit()
        self.queue_finished.emit(*self._run_counts)

    def _job_args(self, job: Job) -> list[str]:
        return ["--input", str(job.input), "--output", str(job.output),
                *settings_to_args(job.settings)]

    def _begin(self, job: Job) -> None:
        self.current = job
        job.reset_progress()
        job.checks = []
        job.log.clear()
        job.status = Status.CHECKING
        job.phase = "preflight checks"
        self._stage = "check"
        self.job_changed.emit(job)
        self.state_changed.emit()
        self.proc.start([*self._job_args(job), "--dry-run"])

    def _log(self, job: Job, line: str) -> None:
        job.add_log(line)
        self.job_log.emit(job, line)

    def _on_log(self, line: str) -> None:
        if self.current is not None:
            self._log(self.current, line)

    def _on_event(self, ev: dict) -> None:
        job = self.current
        if job is None:
            return
        kind = ev.get("event")
        if kind == "preflight":
            job.checks = ev.get("checks", [])
        elif kind == "phase":
            job.phase = ev.get("name", "")
        elif kind == "progress":
            job.done, job.total = ev.get("done", 0), ev.get("total", 0)
            job.fps, job.eta = ev.get("fps", 0.0), ev.get("eta")
            job.elapsed = ev.get("elapsed", 0.0)
        elif kind == "done":
            job.message = f"{ev.get('size_mb', 0):.1f} MB"
        elif kind == "error":
            job.message = ev.get("message", "")
        self.job_changed.emit(job)

    def _on_finished(self, code: int) -> None:
        cancelled = self.proc.cancel_requested
        self.proc.on_finished_cleanup()
        job = self.current
        if job is None:
            return
        skip, self._skip_requested = self._skip_requested, False
        if self._stage == "check":
            if cancelled:
                self._finish(job, Status.CANCELLED, "cancelled before start")
            elif code == 0:
                job.status = Status.RUNNING
                job.phase = "starting"
                self._stage = "run"
                self.job_changed.emit(job)
                self.proc.start(self._job_args(job))
                return
            else:
                failed = [c for c in job.checks if not c.get("ok")]
                msg = ("Preflight failed: " + "; ".join(f"{c['name']}: {c['detail']}" for c in failed)
                       if failed else job.message or f"preflight {exit_code_text(code)}")
                self._finish(job, Status.FAILED, msg)
        else:
            if code == 0:
                took = fmt_duration(job.elapsed)
                self._finish(job, Status.DONE, f"{job.message} in {took}".strip())
            elif cancelled or code == 130:
                self._finish(job, Status.CANCELLED, "cancelled")
            else:
                self._finish(job, Status.FAILED, job.message or exit_code_text(code))
        self.current = None
        if skip or self.active:
            self._next()
        else:
            self.state_changed.emit()

    def _finish(self, job: Job, status: Status, message: str) -> None:
        job.status = status
        job.message = message
        job.phase = ""
        job.eta = None
        if status == Status.DONE:
            self._run_counts[0] += 1
        elif status == Status.FAILED:
            self._run_counts[1] += 1
        self.job_changed.emit(job)

    # ----------------------------------------------------- ad-hoc preflight
    def run_checks(self, job: Job) -> bool:
        if self.check_proc.running:
            return False
        self._check_job = job
        job.checks = []
        self._log(job, "--- running preflight checks ---")
        self.job_changed.emit(job)
        self.check_proc.start([*self._job_args(job), "--dry-run"])
        self.state_changed.emit()
        return True

    def _on_check_event(self, ev: dict) -> None:
        if self._check_job is not None and ev.get("event") == "preflight":
            self._check_job.checks = ev.get("checks", [])
            self.job_changed.emit(self._check_job)

    def _on_check_finished(self, code: int) -> None:
        self.check_proc.on_finished_cleanup()
        job, self._check_job = self._check_job, None
        if job is not None:
            self._log(job, f"--- checks finished ({'ok' if code == 0 else exit_code_text(code)}) ---")
            self.job_changed.emit(job)
        self.state_changed.emit()

    def shutdown(self) -> None:
        """GUI is closing: ask children to cancel. Each also watches our PID,
        so it cleans up by itself even if we exit before it finishes."""
        self.active = False
        for p in (self.proc, self.check_proc):
            if p.running:
                p.cancel()
        self._pool.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------- table model
COLUMNS = ["File", "Source", "Settings", "Status", "Progress", "Speed / ETA", "Output"]
COL_PROGRESS = 4


class JobTableModel(QAbstractTableModel):
    def __init__(self, ctl: QueueController):
        super().__init__()
        self.ctl = ctl
        ctl.jobs_reset.connect(self._reset)
        ctl.job_changed.connect(self._changed)

    def _reset(self) -> None:
        self.beginResetModel()
        self.endResetModel()

    def _changed(self, job: Job) -> None:
        try:
            r = self.ctl.jobs.index(job)
        except ValueError:
            return
        self.dataChanged.emit(self.index(r, 0), self.index(r, len(COLUMNS) - 1))

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.ctl.jobs)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return COLUMNS[section]
        if orientation == Qt.Vertical and role == Qt.DisplayRole:
            return section + 1
        return None

    def job(self, row: int) -> Job:
        return self.ctl.jobs[row]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        job = self.ctl.jobs[index.row()]
        c = index.column()
        if role == Qt.UserRole:
            return job
        if role == Qt.DisplayRole:
            if c == 0:
                return job.input.name
            if c == 1:
                i = job.info
                if job.probe_error:
                    return "unreadable"
                if i is None:
                    return "probing…"
                return f"{i.width}×{i.height} @ {float(i.fps_exact):.2f} · {fmt_duration(i.duration)}"
            if c == 2:
                return settings_summary(job.settings)
            if c == 3:
                if job.status.active and job.phase:
                    return f"{job.status.value}: {job.phase}"
                return job.status.value
            if c == COL_PROGRESS:
                return job.fraction
            if c == 5:
                if job.status == Status.RUNNING and job.total:
                    return f"{job.fps:.1f} fps · {fmt_duration(job.eta) or '…'} left"
                return ""
            if c == 6:
                return job.output.name
        if role == Qt.ToolTipRole:
            if c == 0:
                return str(job.input)
            if c == 6:
                return str(job.output)
            if c == 3 and job.message:
                return job.message
            if c == 1 and job.probe_error:
                return job.probe_error
        if role == Qt.ForegroundRole and c == 3:
            from PySide6.QtGui import QColor
            return {Status.DONE: QColor("#2a9d4b"), Status.FAILED: QColor("#d33"),
                    Status.CANCELLED: QColor("#b80")}.get(job.status)
        return None


class ProgressDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        job: Job = index.data(Qt.UserRole)
        if job is None or (job.status == Status.PENDING and not job.done):
            return super().paint(painter, option, index)
        opt = QStyleOptionProgressBar()
        opt.rect = option.rect.adjusted(2, 3, -2, -3)
        opt.minimum, opt.maximum = 0, 1000
        frac = 1.0 if job.status == Status.DONE else job.fraction
        opt.progress = int(frac * 1000)
        if job.status == Status.RUNNING and job.total:
            opt.text = f"{frac * 100:.1f}%  ({job.done:,}/{job.total:,})"
        elif job.status == Status.DONE:
            opt.text = "100%"
        else:
            opt.text = f"{frac * 100:.0f}%" if job.done else ""
        opt.textVisible = True
        opt.state = option.state | QStyle.State_Horizontal
        QApplication.style().drawControl(QStyle.CE_ProgressBar, opt, painter)

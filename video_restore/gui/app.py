"""Main window and entry point: `wy-video-mosaic-restore-gui` / `python -m video_restore.gui`."""

from __future__ import annotations

import html
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QByteArray, QObject, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QFileDialog, QHeaderView, QLabel, QMainWindow,
    QMessageBox, QPlainTextEdit, QSplitter, QStyle, QTableView, QTabWidget,
    QTextBrowser, QToolBar, QVBoxLayout, QWidget,
)

from .jobqueue import COL_PROGRESS, JobTableModel, ProgressDelegate, QueueController, fmt_duration
from .media import VIDEO_EXTS, available_encoders, gpu_stats, lada_models, reveal, triton_available
from .model import Job, Status, Store, settings_to_config
from .preview import PreviewWindow
from .settings_form import Env, PresetBar, SettingsForm

APP_NAME = "wy-video-mosaic-restore"


class _GpuBridge(QObject):
    text = Signal(object)


def discover_env() -> Env:
    detect, restore = lada_models()
    return Env(encoders=available_encoders(), detect_models=detect,
               restore_models=restore, triton=triton_available())


def _expand(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXTS)
        elif p.is_file():
            out.append(p)
    return out


class MainWindow(QMainWindow):
    def __init__(self, store: Store, env: Env):
        super().__init__()
        self.store = store
        self.env = env
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self.resize(1500, 900)

        self.ctl = QueueController(env, self)
        self.model = JobTableModel(self.ctl)
        self.previews: dict[int, PreviewWindow] = {}
        self._bound_key = None

        # --- queue table
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setItemDelegateForColumn(COL_PROGRESS, ProgressDelegate(self.table))
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.doubleClicked.connect(self._on_double_click)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(QHeaderView.Interactive)
        h.setSectionResizeMode(0, QHeaderView.Stretch)
        h.setMinimumSectionSize(60)
        for col, w in enumerate((0, 130, 190, 140, 170, 140, 160)):
            if w:
                self.table.setColumnWidth(col, w)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.selectionModel().selectionChanged.connect(self._bind_selection)
        self.empty_hint = QLabel("Drop video files or folders here, or click “Add files”.")
        self.empty_hint.setAlignment(Qt.AlignCenter)
        self.empty_hint.setStyleSheet("color: gray; font-size: 15px;")

        # --- details / log
        self.details = QTextBrowser()
        self.details.setOpenLinks(False)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(Job.MAX_LOG)
        self.log.setLineWrapMode(QPlainTextEdit.NoWrap)
        f = self.log.font()
        f.setFamily("Consolas" if sys.platform == "win32" else "monospace")
        self.log.setFont(f)
        self.bottom = QTabWidget()
        self.bottom.addTab(self.details, "Details")
        self.bottom.addTab(self.log, "Log")

        left_top = QWidget()
        lt = QVBoxLayout(left_top)
        lt.setContentsMargins(0, 0, 0, 0)
        lt.addWidget(self.table)
        lt.addWidget(self.empty_hint)
        left = QSplitter(Qt.Vertical)
        left.addWidget(left_top)
        left.addWidget(self.bottom)
        left.setSizes([520, 330])

        # --- settings
        self.form = SettingsForm(env)
        self.form.changed.connect(self._on_form_changed)
        self.presets = PresetBar()
        self.presets.set_presets(store.presets)
        self.presets.load_requested.connect(self._load_preset)
        self.presets.save_requested.connect(self._save_preset)
        self.presets.delete_requested.connect(self._delete_preset)
        self.presets.apply_all_requested.connect(self._apply_all)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(4, 0, 0, 0)
        rl.addWidget(self.form, 1)
        rl.addWidget(self.presets)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([1080, 480])
        self.setCentralWidget(split)

        self._build_actions()

        # --- status bar
        self.gpu_label = QLabel()
        self.statusBar().addPermanentWidget(self.gpu_label)
        self._gpu_pool = ThreadPoolExecutor(max_workers=1)
        self._gpu_bridge = _GpuBridge()
        self._gpu_bridge.text.connect(lambda t: self.gpu_label.setText(t or ""))
        self._gpu_timer = QTimer(self, interval=2000)
        self._gpu_timer.timeout.connect(lambda: self._gpu_pool.submit(
            lambda: self._gpu_bridge.text.emit(gpu_stats())))
        self._gpu_timer.start()
        self._gpu_timer.timeout.emit()

        # --- persistence
        self._save_timer = QTimer(self, singleShot=True, interval=1000)
        self._save_timer.timeout.connect(self._save)

        self.ctl.job_changed.connect(self._on_job_changed)
        self.ctl.job_log.connect(self._on_job_log)
        self.ctl.jobs_reset.connect(self._on_jobs_reset)
        self.ctl.state_changed.connect(self._update_actions)
        self.ctl.queue_finished.connect(self._on_queue_finished)

        self.ctl.restore([Job.from_json(d) for d in store.queue if "input" in d])
        if store.geometry:
            self.restoreGeometry(QByteArray.fromBase64(store.geometry.encode()))
        self._bind_selection()
        self._update_actions()

    # ---------------------------------------------------------------- actions
    def _build_actions(self) -> None:
        st = self.style()
        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(tb)

        def act(text, icon, slot, shortcut=None, tip=None):
            a = QAction(st.standardIcon(icon), text, self)
            a.triggered.connect(slot)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if tip:
                a.setToolTip(tip)
            tb.addAction(a)
            return a

        self.a_add = act("Add files", QStyle.SP_FileDialogNewFolder, self._add_files, "Ctrl+O")
        self.a_remove = act("Remove", QStyle.SP_TrashIcon, self._remove, QKeySequence.Delete)
        self.a_up = act("Up", QStyle.SP_ArrowUp, lambda: self._move(-1), "Ctrl+Up")
        self.a_down = act("Down", QStyle.SP_ArrowDown, lambda: self._move(1), "Ctrl+Down")
        self.a_retry = act("Reset", QStyle.SP_BrowserReload, self._retry,
                           tip="Put failed / cancelled / done jobs back to Pending")
        self.a_clear = act("Clear done", QStyle.SP_DialogResetButton, self.ctl.clear_finished)
        tb.addSeparator()
        self.a_start = act("Start queue", QStyle.SP_MediaPlay, self._start, "F5")
        self.a_skip = act("Skip current", QStyle.SP_MediaSkipForward, self.ctl.skip_current,
                          tip="Cancel the running job and continue with the next one")
        self.a_stop = act("Stop", QStyle.SP_MediaStop, self.ctl.stop,
                          tip="Cancel the running job and stop the queue")
        tb.addSeparator()
        self.a_preview = act("Preview…", QStyle.SP_DesktopIcon, self._open_preview, "Ctrl+P",
                             tip="Render a short clip with these settings and compare before/after")
        self.a_check = act("Run checks", QStyle.SP_DialogApplyButton, self._run_checks,
                           tip="Preflight: ffmpeg encoder, GPU, model weights")
        self.a_reveal = act("Show output", QStyle.SP_DirOpenIcon, self._reveal)

    def _selected(self) -> list[Job]:
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [self.ctl.jobs[r] for r in rows if r < len(self.ctl.jobs)]

    def _update_actions(self) -> None:
        sel = self._selected()
        running = self.ctl.active or self.ctl.busy
        self.a_remove.setEnabled(any(not j.status.active for j in sel))
        self.a_up.setEnabled(len(sel) == 1)
        self.a_down.setEnabled(len(sel) == 1)
        self.a_retry.setEnabled(any(j.status in (Status.FAILED, Status.CANCELLED, Status.DONE)
                                    for j in sel))
        self.a_start.setEnabled(not running and self.ctl.pending_count() > 0)
        self.a_stop.setEnabled(running)
        self.a_skip.setEnabled(self.ctl.busy)
        self.a_preview.setEnabled(len(sel) == 1)
        self.a_check.setEnabled(len(sel) == 1 and not self.ctl.check_proc.running)
        self.a_reveal.setEnabled(len(sel) == 1)
        self.empty_hint.setVisible(not self.ctl.jobs)
        cur = self.ctl.current
        if cur is not None and cur.status == Status.RUNNING and cur.total:
            self.setWindowTitle(f"[{cur.fraction * 100:.0f}%] {cur.input.name} – {APP_NAME}")
        elif running:
            self.setWindowTitle(f"[running] {APP_NAME}")
        else:
            self.setWindowTitle(APP_NAME)
        n_pending = self.ctl.pending_count()
        if running and cur is not None:
            self.statusBar().showMessage(f"Processing {cur.input.name} · {n_pending} more pending")
        elif not running:
            self.statusBar().showMessage(f"{len(self.ctl.jobs)} jobs · {n_pending} pending")

    # ------------------------------------------------------------- job edits
    def _add_paths(self, paths: list[Path]) -> None:
        files = _expand(paths)
        if not files:
            return
        added = self.ctl.add_files(files, self.store.last)
        self._select_job(added[-1])
        self._schedule_save()

    def _add_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, "Add videos", "",
                                                f"Videos ({exts});;All files (*)")
        self._add_paths([Path(f) for f in files])

    def _remove(self) -> None:
        self.ctl.remove(self._selected())
        self._schedule_save()

    def _move(self, d: int) -> None:
        sel = self._selected()
        if len(sel) == 1:
            self.ctl.move(sel[0], d)
            self._select_job(sel[0])
            self._schedule_save()

    def _retry(self) -> None:
        self.ctl.reset_to_pending(self._selected())
        self._bind_selection(force=True)
        self._schedule_save()

    def _select_job(self, job: Job) -> None:
        try:
            r = self.ctl.jobs.index(job)
        except ValueError:
            return
        self.table.selectRow(r)

    def _on_double_click(self, index) -> None:
        job = self.ctl.jobs[index.row()]
        if job.status == Status.DONE:
            reveal(job.output)
        else:
            self._open_preview()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self._add_paths([Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()])

    # ------------------------------------------------------- settings binding
    def _bind_selection(self, *_, force: bool = False) -> None:
        sel = self._selected()
        key = (tuple(j.id for j in sel), tuple(j.status.editable for j in sel))
        if key != self._bound_key or force:
            self._bound_key = key
            if not sel:
                self.form.set_values(self.store.last, None, None, None,
                                     header="Defaults for newly added files")
            elif len(sel) == 1:
                j = sel[0]
                ro = not j.status.editable
                hdr = j.input.name + ("  (read-only while " + j.status.value.lower() + ")"
                                      if j.status.active else "  (finished – Reset to edit)"
                                      if j.status == Status.DONE else "")
                self.form.set_values(j.settings, j.input, j.output, j.info, header=hdr,
                                     read_only=ro or j.status == Status.DONE,
                                     other_outputs=self.ctl.outputs_except(j))
            else:
                n_edit = sum(j.status.editable for j in sel)
                self.form.set_values(sel[0].settings, None, None, None,
                                     header=f"{len(sel)} jobs selected – edits apply to "
                                            f"{n_edit} editable job(s)",
                                     read_only=n_edit == 0, output_editable=False)
        self._show_details()
        self._show_log()
        self._update_actions()

    def _on_form_changed(self) -> None:
        values = self.form.values()
        sel = self._selected()
        self.store.last = values
        if len(sel) == 1:
            self.ctl.update_settings(sel[0], values, self.form.output_path())
        else:
            for j in sel:
                self.ctl.update_settings(j, values)
        self._show_details()
        self._schedule_save()

    def _load_preset(self, settings: dict) -> None:
        sel = self._selected()
        out = sel[0].output if len(sel) == 1 else None
        info = sel[0].info if len(sel) == 1 else None
        inp = sel[0].input if len(sel) == 1 else None
        self.form.set_values(settings, inp, out, info, header=self.form.header.text(),
                             output_editable=len(sel) == 1,
                             other_outputs=self.ctl.outputs_except(sel[0]) if len(sel) == 1 else set())
        self._on_form_changed()

    def _save_preset(self, name: str) -> None:
        self.store.presets[name] = self.form.values()
        self.presets.set_presets(self.store.presets)
        self.presets.combo.setCurrentText(name)
        self._schedule_save()

    def _delete_preset(self, name: str) -> None:
        self.store.presets.pop(name, None)
        self.presets.set_presets(self.store.presets)
        self._schedule_save()

    def _apply_all(self) -> None:
        values = self.form.values()
        n = 0
        for j in self.ctl.jobs:
            if j.status == Status.PENDING:
                self.ctl.update_settings(j, values)
                n += 1
        self.statusBar().showMessage(f"Applied settings to {n} pending job(s)", 4000)
        self._schedule_save()

    # --------------------------------------------------------- details / log
    def _show_details(self) -> None:
        sel = self._selected()
        if len(sel) != 1:
            self.details.setHtml("<p style='color:gray'>Select a single job to see its plan, "
                                 "checks and result.</p>")
            return
        j = sel[0]
        e = html.escape
        parts = [f"<h3 style='margin:0'>{e(j.input.name)}</h3>",
                 f"<p>Status: <b>{e(j.status.value)}</b>"
                 + (f" — {e(j.message)}" if j.message else "") + "</p>"]
        if j.status == Status.RUNNING and j.total:
            parts.append(f"<p>{j.done:,}/{j.total:,} frames · {j.fps:.1f} fps · "
                         f"elapsed {fmt_duration(j.elapsed)} · ETA {fmt_duration(j.eta) or '…'}</p>")
        errors, warns = self.ctl.job_issues(j)
        if errors or warns:
            parts.append("<p>" + "<br>".join(
                [f"<span style='color:#d33'>✖ {e(x)}</span>" for x in errors]
                + [f"<span style='color:#b80'>⚠ {e(x)}</span>" for x in warns]) + "</p>")
        if j.info is not None:
            try:
                from ..pipeline import describe_plan
                plan = describe_plan(settings_to_config(j.settings, j.input, j.output), j.info)
                parts.append("<b>Plan</b><pre style='margin-top:2px'>"
                             + e("\n".join(plan)) + "</pre>")
            except Exception as ex:  # noqa: BLE001
                parts.append(f"<p>Plan unavailable: {e(str(ex))}</p>")
        if j.checks:
            rows = "".join(
                f"<tr><td>{'✔' if c['ok'] else '✖'}</td><td><b>{e(c['name'])}</b></td>"
                f"<td style='color:{'inherit' if c['ok'] else '#d33'}'>{e(c['detail'])}</td></tr>"
                for c in j.checks)
            parts.append(f"<b>Preflight checks</b><table cellspacing=4>{rows}</table>")
        elif self.ctl._check_job is j:
            parts.append("<p><i>Running preflight checks…</i></p>")
        sb = self.details.verticalScrollBar()
        pos = sb.value()
        self.details.setHtml("".join(parts))
        sb.setValue(pos)

    def _show_log(self) -> None:
        sel = self._selected()
        self.log.setPlainText("\n".join(sel[0].log) if len(sel) == 1 else "")
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def _on_job_log(self, job: Job, line: str) -> None:
        sel = self._selected()
        if len(sel) == 1 and sel[0] is job:
            self.log.appendPlainText(line)

    def _on_job_changed(self, job: Job) -> None:
        sel = self._selected()
        if job in sel:
            key = (tuple(j.id for j in sel), tuple(j.status.editable for j in sel))
            if key != self._bound_key:
                self._bind_selection()      # editability changed: rebind the form
            else:
                self._show_details()        # progress tick: cheap refresh only
                self._update_actions()
        else:
            self._update_actions()
        if not job.status.active:
            self._schedule_save()

    def _on_jobs_reset(self) -> None:
        self._bound_key = None
        self._bind_selection()

    def _on_queue_finished(self, done: int, failed: int) -> None:
        msg = f"Queue finished: {done} done, {failed} failed"
        self.statusBar().showMessage(msg)
        QApplication.alert(self)
        self._update_actions()

    # ------------------------------------------------------------- run / GPU
    def _gpu_busy_reason(self, for_preview: PreviewWindow | None = None) -> str:
        if self.ctl.busy:
            return "the queue is processing a job on the GPU"
        for p in self.previews.values():
            if p is not for_preview and p.busy:
                return f"a preview of {p.job.input.name} is rendering"
        return ""

    def _start(self) -> None:
        reason = self._gpu_busy_reason()
        if reason:
            QMessageBox.information(self, APP_NAME, f"Can't start the queue: {reason}.")
            return
        self.ctl.start()

    def _run_checks(self) -> None:
        sel = self._selected()
        if len(sel) == 1 and self.ctl.run_checks(sel[0]):
            self.bottom.setCurrentWidget(self.details)
            self._show_details()

    def _open_preview(self) -> None:
        sel = self._selected()
        if len(sel) != 1:
            return
        job = sel[0]
        win = self.previews.get(job.id)
        if win is None:
            win = PreviewWindow(job, lambda: self._gpu_busy_reason(win))
            win.busy_changed.connect(self._update_actions)
            self.previews[job.id] = win
        win.show()
        win.raise_()
        win.activateWindow()

    def _reveal(self) -> None:
        sel = self._selected()
        if len(sel) == 1:
            j = sel[0]
            reveal(j.output if j.output.exists() else j.input)

    # ----------------------------------------------------------- persistence
    def _schedule_save(self) -> None:
        self._save_timer.start()

    def _save(self) -> None:
        self.store.queue = [j.to_json() for j in self.ctl.jobs]
        self.store.geometry = bytes(self.saveGeometry().toBase64()).decode()
        try:
            self.store.save()
        except OSError as e:
            self.statusBar().showMessage(f"Could not save settings: {e}", 5000)

    def closeEvent(self, e):
        busy = self.ctl.busy or any(p.busy for p in self.previews.values())
        if busy:
            r = QMessageBox.question(
                self, APP_NAME,
                "A job is still running. Quit and cancel it?\n\n"
                "The job is cancelled cleanly (partial output removed); it will be "
                "Pending again next time.")
            if r != QMessageBox.Yes:
                e.ignore()
                return
        self.ctl.shutdown()
        for p in self.previews.values():
            p.close()
        self._gpu_timer.stop()
        self._gpu_pool.shutdown(wait=False, cancel_futures=True)
        self._save()
        super().closeEvent(e)


def main(argv: list[str] | None = None) -> int:
    app = QApplication(sys.argv if argv is None else argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("wy")
    cfg_dir = Path(QStandardPaths.writableLocation(QStandardPaths.AppConfigLocation))
    store = Store(cfg_dir / "gui.json")
    win = MainWindow(store, discover_env())
    win.show()
    args = [Path(a) for a in app.arguments()[1:] if not a.startswith("-")]
    if args:
        win._add_paths(args)
    return app.exec()

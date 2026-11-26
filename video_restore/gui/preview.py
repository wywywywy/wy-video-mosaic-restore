"""Before/after preview: render a short clip with a job's settings and compare
it against the source with a wipe / side-by-side view."""

from __future__ import annotations

import itertools
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QProgressBar, QPushButton,
    QSlider, QVBoxLayout, QWidget,
)

from .jobqueue import exit_code_text, fmt_duration
from .media import grab_frame, open_file
from .model import Job, settings_summary, settings_to_args
from .runner import CliProcess

PREVIEW_DIR = Path(tempfile.gettempdir()) / "wy-video-restore-preview"
_counter = itertools.count(1)


class FrameGrabber(QObject):
    """Async ffmpeg frame grabs; only the latest request per tag is delivered."""

    ready = Signal(str, object)  # tag, QImage | None

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._gen: dict[str, int] = {}

    def request(self, tag: str, path: Path, t: float) -> None:
        gen = self._gen.get(tag, 0) + 1
        self._gen[tag] = gen

        def work():
            img = grab_frame(path, t)
            if self._gen.get(tag) == gen:
                self.ready.emit(tag, img)
        self._pool.submit(work)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class CompareView(QWidget):
    """Wipe / side-by-side / single view of source vs processed.

    Left-drag moves the wipe divider (pans in other modes); right/middle-drag
    pans; wheel zooms around the cursor; double-click fits.
    """

    zoom_changed = Signal(str)
    WIPE, SIDE, PROCESSED, SOURCE = range(4)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self.src = None
        self.out = None
        self.mode = self.WIPE
        self.zoom: float | None = None   # None = fit
        self.center: QPointF | None = None
        self.split = 0.5
        self._drag: str | None = None
        self._last = QPointF()
        self.message = "Pick a position and click Render preview."

    # ----------------------------------------------------------------- state
    def set_images(self, src, out) -> None:
        old = self._ref_size()
        self.src, self.out = src, out
        if self._ref_size() != old:
            self.zoom, self.center = None, None
            self.zoom_changed.emit("Fit")
        self.update()

    def set_mode(self, mode: int) -> None:
        self.mode = mode
        self.update()

    def set_zoom(self, z: float | None) -> None:
        self.zoom = z
        if z is None:
            self.center = None
        self.zoom_changed.emit(self._zoom_text())
        self.update()

    def _zoom_text(self) -> str:
        return "Fit" if self.zoom is None else f"{self.zoom * 100:.0f}%"

    def _ref_size(self) -> tuple[int, int] | None:
        img = self.out if self.out is not None else self.src
        return None if img is None else (img.width(), img.height())

    def _viewports(self) -> list[QRectF]:
        r = QRectF(self.rect())
        if self.mode == self.SIDE and self.out is not None and self.src is not None:
            w = r.width() / 2
            return [QRectF(r.x(), r.y(), w - 1, r.height()), QRectF(r.x() + w + 1, r.y(), w - 1, r.height())]
        return [r]

    def _scale(self, vp: QRectF) -> float:
        W, H = self._ref_size()
        if self.zoom is None:
            return min(vp.width() / W, vp.height() / H)
        return self.zoom

    def _center(self) -> QPointF:
        if self.center is None:
            W, H = self._ref_size()
            return QPointF(W / 2, H / 2)
        return self.center

    def _target(self, vp: QRectF) -> QRectF:
        W, H = self._ref_size()
        s = self._scale(vp)
        c = self._center()
        return QRectF(vp.center().x() - c.x() * s, vp.center().y() - c.y() * s, W * s, H * s)

    # --------------------------------------------------------------- paint
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 24, 24))
        if self._ref_size() is None:
            p.setPen(QColor(170, 170, 170))
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.message)
            return
        vps = self._viewports()
        s = self._scale(vps[0])
        p.setRenderHint(QPainter.SmoothPixmapTransform, s < 2)
        if self.out is None or self.src is None:
            img = self.out if self.out is not None else self.src
            p.drawImage(self._target(vps[0]), img)
            self._label(p, vps[0], "Processed" if self.out is not None else "Source", left=True)
            return
        if self.mode == self.SIDE:
            for vp, img, name in ((vps[0], self.src, "Source"), (vps[1], self.out, "Processed")):
                p.save()
                p.setClipRect(vp)
                p.drawImage(self._target(vp), img)
                p.restore()
                self._label(p, vp, name, left=True)
            return
        vp = vps[0]
        tgt = self._target(vp)
        if self.mode == self.PROCESSED:
            p.drawImage(tgt, self.out)
            self._label(p, vp, "Processed", left=True)
        elif self.mode == self.SOURCE:
            p.drawImage(tgt, self.src)
            self._label(p, vp, "Source (resized)", left=True)
        else:
            x = vp.x() + vp.width() * self.split
            p.save()
            p.setClipRect(QRectF(vp.x(), vp.y(), x - vp.x(), vp.height()))
            p.drawImage(tgt, self.src)
            p.restore()
            p.save()
            p.setClipRect(QRectF(x, vp.y(), vp.right() - x, vp.height()))
            p.drawImage(tgt, self.out)
            p.restore()
            p.setPen(QPen(QColor(255, 255, 255, 220), 2))
            p.drawLine(QPointF(x, vp.top()), QPointF(x, vp.bottom()))
            p.setBrush(QColor(255, 255, 255, 220))
            p.drawEllipse(QPointF(x, vp.center().y()), 7, 7)
            self._label(p, vp, "Source", left=True)
            self._label(p, vp, "Processed", left=False)

    def _label(self, p: QPainter, vp: QRectF, text: str, left: bool) -> None:
        f = QFont(self.font())
        f.setBold(True)
        p.setFont(f)
        fm = p.fontMetrics()
        w, h = fm.horizontalAdvance(text) + 12, fm.height() + 6
        x = vp.x() + 8 if left else vp.right() - w - 8
        r = QRectF(x, vp.y() + 8, w, h)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        p.drawRoundedRect(r, 4, 4)
        p.setPen(QColor(255, 255, 255))
        p.drawText(r, Qt.AlignCenter, text)

    # --------------------------------------------------------------- input
    def mousePressEvent(self, e):
        self._last = e.position()
        if self._ref_size() is None:
            return
        wipe = self.mode == self.WIPE and self.out is not None and self.src is not None
        self._drag = "split" if (e.button() == Qt.LeftButton and wipe) else "pan"
        if self._drag == "split":
            self._move_split(e.position().x())

    def mouseMoveEvent(self, e):
        if self._drag == "split":
            self._move_split(e.position().x())
        elif self._drag == "pan":
            vp = self._viewports()[0]
            s = self._scale(vp)
            d = e.position() - self._last
            self._last = e.position()
            if self.zoom is None:
                self.zoom = s
            self.center = self._center() - QPointF(d.x() / s, d.y() / s)
            self.zoom_changed.emit(self._zoom_text())
            self.update()

    def mouseReleaseEvent(self, _):
        self._drag = None

    def mouseDoubleClickEvent(self, _):
        self.set_zoom(None)

    def _move_split(self, x: float) -> None:
        self.split = min(1.0, max(0.0, x / max(1, self.width())))
        self.update()

    def wheelEvent(self, e):
        if self._ref_size() is None:
            return
        steps = e.angleDelta().y() / 120
        if not steps:
            return
        vps = self._viewports()
        vp = next((v for v in vps if v.contains(e.position())), vps[0])
        s = self._scale(vp)
        new = min(16.0, max(0.05, s * (1.25 ** steps)))
        # Keep the image point under the cursor fixed.
        c = self._center()
        pos = e.position()
        img_pt = QPointF(c.x() + (pos.x() - vp.center().x()) / s,
                         c.y() + (pos.y() - vp.center().y()) / s)
        self.zoom = new
        self.center = QPointF(img_pt.x() - (pos.x() - vp.center().x()) / new,
                              img_pt.y() - (pos.y() - vp.center().y()) / new)
        self.zoom_changed.emit(self._zoom_text())
        self.update()


class PreviewWindow(QWidget):
    """Per-job preview window. `gpu_busy()` returns a reason string when the
    GPU is taken by a queue job (renders are refused then)."""

    busy_changed = Signal()

    def __init__(self, job: Job, gpu_busy, parent=None):
        super().__init__(parent, Qt.Window)
        self.job = job
        self.gpu_busy = gpu_busy
        self.setWindowTitle(f"Preview – {job.input.name}")
        self.resize(1280, 860)
        self.proc = CliProcess(self)
        self.proc.event.connect(self._on_event)
        self.proc.log_line.connect(self._on_log)
        self.proc.finished.connect(self._on_finished)
        self.grabber = FrameGrabber(self)
        self.grabber.ready.connect(self._on_frame)
        self._preview: Path | None = None
        self._clip_start = 0.0
        self._clip_len = 0.0
        self._src_img = None
        self._out_img = None
        self._last_error = ""

        dur = job.info.duration if job.info else 0.0
        self.fps = float(job.info.fps_exact) if job.info else 30.0

        # --- row 1: choose the clip
        self.pos = QSlider(Qt.Horizontal)
        self.pos.setRange(0, max(0, int(dur * 1000)))
        self.pos.setSingleStep(int(1000 / self.fps))
        self.pos.setPageStep(10_000)
        self.pos_label = QLabel()
        self.clip_len = QDoubleSpinBox(minimum=0.5, maximum=20.0, singleStep=0.5, value=2.0,
                                       suffix=" s", decimals=1)
        self.clip_len.setToolTip("Clip length. lada works on whole clips, so 2s+ gives "
                                 "it realistic temporal context.")
        self.render_btn = QPushButton("Render preview")
        self.render_btn.setDefault(True)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Position"))
        row1.addWidget(self.pos, 1)
        row1.addWidget(self.pos_label)
        row1.addSpacing(12)
        row1.addWidget(QLabel("Length"))
        row1.addWidget(self.clip_len)
        row1.addWidget(self.render_btn)
        row1.addWidget(self.cancel_btn)

        # --- row 2: status
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setMaximumWidth(260)
        self.bar.setVisible(False)
        row2 = QHBoxLayout()
        row2.addWidget(self.status, 1)
        row2.addWidget(self.bar)

        # --- row 3: compare controls
        self.inner = QSlider(Qt.Horizontal)
        self.inner.setEnabled(False)
        self.inner_label = QLabel()
        self.mode = QComboBox()
        self.mode.addItems(["Wipe", "Side by side", "Processed only", "Source only"])
        self.zoom_label = QLabel("Fit")
        self.zoom_label.setMinimumWidth(44)
        fit = QPushButton("Fit")
        one = QPushButton("100%")
        two = QPushButton("200%")
        self.open_btn = QPushButton("Open preview video")
        self.open_btn.setEnabled(False)
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Frame in clip"))
        row3.addWidget(self.inner, 1)
        row3.addWidget(self.inner_label)
        row3.addSpacing(12)
        row3.addWidget(self.mode)
        for w in (fit, one, two, self.zoom_label, self.open_btn):
            row3.addWidget(w)

        self.view = CompareView()

        lay = QVBoxLayout(self)
        lay.addLayout(row1)
        lay.addLayout(row2)
        lay.addLayout(row3)
        lay.addWidget(self.view, 1)
        hint = QLabel("Drag to move the divider · right-drag to pan · wheel to zoom · "
                      "double-click to fit")
        hint.setStyleSheet("color: gray;")
        lay.addWidget(hint)

        self._pos_timer = QTimer(self, singleShot=True, interval=120)
        self._pos_timer.timeout.connect(self._grab_source)
        self._inner_timer = QTimer(self, singleShot=True, interval=80)
        self._inner_timer.timeout.connect(self._grab_pair)
        self.pos.valueChanged.connect(self._on_pos)
        self.inner.valueChanged.connect(self._on_inner)
        self.render_btn.clicked.connect(self.render)
        self.cancel_btn.clicked.connect(self.proc.cancel)
        self.mode.currentIndexChanged.connect(self.view.set_mode)
        fit.clicked.connect(lambda: self.view.set_zoom(None))
        one.clicked.connect(lambda: self.view.set_zoom(1.0))
        two.clicked.connect(lambda: self.view.set_zoom(2.0))
        self.view.zoom_changed.connect(self.zoom_label.setText)
        self.open_btn.clicked.connect(lambda: self._preview and open_file(self._preview))

        if job.info is None:
            self.status.setText("Source not probed yet – close and reopen in a moment.")
            self.render_btn.setEnabled(False)
        else:
            self.pos.setValue(int(dur * 1000 * 0.25))
            self._on_pos()
        self._show_settings_status()

    @property
    def busy(self) -> bool:
        return self.proc.running

    def _show_settings_status(self) -> None:
        self.status.setText(f"Settings: {settings_summary(self.job.settings)}  "
                            "(edit them in the main window; each render uses the current ones)")

    # ------------------------------------------------------------ scrubbing
    def _on_pos(self, *_):
        t = self.pos.value() / 1000
        self.pos_label.setText(f"{fmt_duration(t)}.{int(t * 10) % 10}")
        if self._preview is not None and not (self._clip_start <= t <= self._clip_start + self._clip_len):
            # Moved away from the rendered clip: back to source-only.
            self._out_img = None
            self.inner.setEnabled(False)
        self._pos_timer.start()

    def _grab_source(self) -> None:
        if self.inner.isEnabled():
            return  # compare mode: the inner slider drives the frames
        self.grabber.request("src", self.job.input, self.pos.value() / 1000)

    def _on_inner(self, *_):
        t = self.inner.value() / 1000
        self.inner_label.setText(f"+{t:.2f}s")
        self._inner_timer.start()

    def _grab_pair(self) -> None:
        if self._preview is None:
            return
        t = self.inner.value() / 1000
        self.grabber.request("src", self.job.input, self._clip_start + t)
        self.grabber.request("out", self._preview, t)

    def _on_frame(self, tag: str, img) -> None:
        if tag == "src":
            self._src_img = img
        else:
            self._out_img = img
        out = self._out_img if self.inner.isEnabled() else None
        self.view.set_images(self._src_img, out)

    # ------------------------------------------------------------- rendering
    def render(self) -> None:
        reason = self.gpu_busy()
        if reason:
            self.status.setText(f"<span style='color:#b80'>Can't render now: {reason}</span>")
            return
        info = self.job.info
        start = self.pos.value() / 1000
        length = min(self.clip_len.value(), max(0.1, info.duration - start))
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        out = PREVIEW_DIR / f"{self.job.input.stem}_preview_{next(_counter)}.mp4"
        settings = dict(self.job.settings, temp_dir=str(PREVIEW_DIR))
        self._pending = (start, length, out)
        self._last_error = ""
        self.render_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.bar.setVisible(True)
        self.bar.setRange(0, 0)
        self.status.setText(f"Rendering {length:.1f}s at {fmt_duration(start)} "
                            f"with {settings_summary(self.job.settings)}… "
                            "(model loading takes ~30–60s)")
        self.proc.start(["--input", str(self.job.input), "--output", str(out),
                         *settings_to_args(settings),
                         "--clip-start", f"{start:.3f}", "--clip-duration", f"{length:.3f}"])
        self.busy_changed.emit()

    def _on_event(self, ev: dict) -> None:
        kind = ev.get("event")
        if kind == "phase":
            self.status.setText(f"Preview: {ev.get('name')}…")
        elif kind == "progress" and ev.get("total"):
            self.bar.setRange(0, ev["total"])
            self.bar.setValue(ev.get("done", 0))
            self.status.setText(f"Preview: encoding {ev.get('done')}/{ev['total']} "
                                f"({ev.get('fps', 0):.1f} fps)")
        elif kind == "error":
            self._last_error = ev.get("message", "")

    def _on_log(self, line: str) -> None:
        if " ERROR " in line and not self._last_error:
            self._last_error = line.split(": ", 1)[-1]

    def _on_finished(self, code: int) -> None:
        cancelled = self.proc.cancel_requested
        self.proc.on_finished_cleanup()
        self.render_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.bar.setVisible(False)
        self.busy_changed.emit()
        start, length, out = self._pending
        if code != 0 or not out.is_file():
            msg = "cancelled" if cancelled else (self._last_error or exit_code_text(code))
            self.status.setText(f"<span style='color:#d33'>Preview failed: {msg}</span>")
            return
        if self._preview is not None and self._preview != out:
            self._preview.unlink(missing_ok=True)
        self._preview, self._clip_start, self._clip_len = out, start, length
        self.open_btn.setEnabled(True)
        self.status.setText(f"Preview ready: {length:.1f}s from {fmt_duration(start)} · "
                            f"{settings_summary(self.job.settings)}")
        self.inner.blockSignals(True)
        self.inner.setRange(0, max(0, int((length - 1 / self.fps) * 1000)))
        self.inner.setSingleStep(max(1, int(1000 / self.fps)))
        self.inner.setValue(self.inner.maximum() // 2)
        self.inner.blockSignals(False)
        self.inner.setEnabled(True)
        self._on_inner()

    def closeEvent(self, e):
        if self.proc.running:
            self.proc.cancel()
        self.grabber.shutdown()
        if self._preview is not None:
            try:
                self._preview.unlink(missing_ok=True)
            except OSError:
                pass  # still open in a player
        super().closeEvent(e)

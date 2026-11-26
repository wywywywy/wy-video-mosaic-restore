"""Settings editor bound to one or more queued jobs (or the new-file defaults)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QScrollArea, QSpinBox, QToolButton,
    QVBoxLayout, QWidget,
)

from .model import default_settings, normalize_settings


@dataclass
class Env:
    encoders: list[str] = field(default_factory=list)
    detect_models: list[str] = field(default_factory=list)
    restore_models: list[str] = field(default_factory=list)
    triton: bool = False


def validate(s: dict, inp: Path | None, out: Path | None, env: Env,
             other_outputs: set[Path] = frozenset()) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors block a job from starting."""
    errors: list[str] = []
    warns: list[str] = []
    if int(s["upscale"]) > 1:
        if s["upscaler"] == "realesrgan" and not s.get("upscale_model"):
            errors.append("Real-ESRGAN needs a model file (.pth).")
        if s.get("upscale_model") and not Path(s["upscale_model"]).is_file():
            errors.append(f"Upscale model not found: {s['upscale_model']}")
        if s.get("compile") and not env.triton:
            errors.append("torch.compile needs Triton (pip install -e \".[compile]\").")
    if int(s["rife_multiplier"]) > 1 and not Path(s["rife_weights"]).is_file():
        if s["interpolator"] == "rife":
            errors.append(f"RIFE weights not found: {s['rife_weights']}")
        else:
            warns.append("RIFE weights not found, so there is no fallback if "
                         "NVIDIA frame generation fails to load.")
    if not s["skip_mosaic"]:
        for label, name, known in (("Detection", s["detect_model"], env.detect_models),
                                   ("Restoration", s["lada_model"], env.restore_models)):
            if name not in known and not Path(name).is_file():
                errors.append(f"{label} model '{name}' is not installed "
                              f"(not a known name with weights, nor a file).")
    if env.encoders and s["encoder"] not in env.encoders:
        warns.append(f"Encoder '{s['encoder']}' is not in your ffmpeg build.")
    if inp is not None and out is not None:
        try:
            same = out.resolve() == inp.resolve()
        except OSError:
            same = False
        if same:
            errors.append("Output file is the same as the input.")
        elif out.exists():
            warns.append("Output file already exists and will be overwritten.")
        if out in other_outputs:
            errors.append("Another queued job writes to the same output file.")
    if s["skip_mosaic"] and int(s["upscale"]) <= 1 and int(s["rife_multiplier"]) <= 1:
        warns.append("All stages are off: this is a plain re-encode.")
    return errors, warns


class PathEdit(QWidget):
    textChanged = Signal(str)

    def __init__(self, mode: str = "open", filter: str = "", placeholder: str = ""):
        super().__init__()
        self.mode, self.filter = mode, filter
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.textChanged.connect(self.textChanged)
        btn = QToolButton(text="…")
        btn.clicked.connect(self._browse)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.edit, 1)
        lay.addWidget(btn)

    def _browse(self) -> None:
        cur = self.edit.text()
        if self.mode == "dir":
            p = QFileDialog.getExistingDirectory(self, "Choose folder", cur)
        elif self.mode == "save":
            p, _ = QFileDialog.getSaveFileName(self, "Output file", cur, self.filter)
        else:
            p, _ = QFileDialog.getOpenFileName(self, "Choose file", cur, self.filter)
        if p:
            self.edit.setText(str(Path(p)))

    def text(self) -> str:
        return self.edit.text().strip()

    def setText(self, t: str) -> None:
        self.edit.setText(t)


class ModelCombo(QWidget):
    """Editable combo of known model names plus a browse-for-file button."""

    textChanged = Signal(str)

    def __init__(self, names: list[str], filter: str):
        super().__init__()
        self.combo = QComboBox(editable=True)
        self.combo.addItems(names)
        self.combo.currentTextChanged.connect(self.textChanged)
        self.filter = filter
        btn = QToolButton(text="…")
        btn.setToolTip("Use a custom weights file")
        btn.clicked.connect(self._browse)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.combo, 1)
        lay.addWidget(btn)

    def _browse(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Choose weights", "", self.filter)
        if p:
            self.combo.setCurrentText(str(Path(p)))

    def text(self) -> str:
        return self.combo.currentText().strip()

    def setText(self, t: str) -> None:
        self.combo.setCurrentText(t)


def _factor_combo(choices: list[tuple[str, int]]) -> QComboBox:
    c = QComboBox()
    for label, v in choices:
        c.addItem(label, v)
    return c


def _set_combo_data(c: QComboBox, v) -> None:
    i = c.findData(v)
    c.setCurrentIndex(max(0, i))


class SettingsForm(QWidget):
    changed = Signal()

    def __init__(self, env: Env):
        super().__init__()
        self.env = env
        self._loading = False
        self._info = None
        self._input: Path | None = None
        self._other_outputs: set[Path] = set()

        self.header = QLabel()
        self.header.setWordWrap(True)
        self.header.setStyleSheet("font-weight: 600;")

        # --- output ---
        self.output = PathEdit("save", "MP4 (*.mp4);;Matroska (*.mkv)")
        g_out = QGroupBox("Output")
        f = QFormLayout(g_out)
        f.addRow("File", self.output)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        f.addRow("Result", self.summary)

        # --- mosaic ---
        self.mosaic = QCheckBox("Remove mosaic (lada)")
        self.lada_model = ModelCombo(env.restore_models or ["basicvsrpp-v1.2"], "Weights (*.pth)")
        self.detect_model = ModelCombo(env.detect_models or ["v4-fast"], "Weights (*.pt)")
        self.max_clip = QSpinBox(minimum=10, maximum=2000, singleStep=10)
        self.max_clip.setToolTip("Higher = more temporal stability, more memory")
        g_mos = QGroupBox("Mosaic removal")
        f = QFormLayout(g_mos)
        f.addRow(self.mosaic)
        f.addRow("Restoration model", self.lada_model)
        f.addRow("Detection model", self.detect_model)
        f.addRow("Clip buffer (frames)", self.max_clip)

        # --- upscale ---
        self.upscale = _factor_combo([("Off", 1), ("2x", 2), ("3x", 3), ("4x", 4)])
        self.upscaler = QComboBox()
        self.upscaler.addItem("NVIDIA VSR (fast, no weights)", "nvvfx")
        self.upscaler.addItem("Real-ESRGAN / ESRGAN (.pth)", "realesrgan")
        self.upscale_model = PathEdit("open", "ESRGAN weights (*.pth)", "e.g. RealESRGAN_x4plus.pth")
        self.tile = QSpinBox(minimum=0, maximum=4096, singleStep=64, specialValueText="Off")
        self.tile.setToolTip("Tile size to bound VRAM on large frames (e.g. 256)")
        self.compile = QCheckBox("torch.compile (~15% faster, ~20s warmup)")
        if not env.triton:
            self.compile.setToolTip("Needs Triton: pip install -e \".[compile]\"")
        g_up = QGroupBox("Upscale")
        f = QFormLayout(g_up)
        f.addRow("Factor", self.upscale)
        f.addRow("Backend", self.upscaler)
        f.addRow("Model", self.upscale_model)
        f.addRow("Tiling", self.tile)
        f.addRow(self.compile)
        self._up_form = f

        # --- interpolation ---
        self.rife = _factor_combo([("Off", 1), ("2x", 2), ("4x", 4)])
        self.interpolator = QComboBox()
        self.interpolator.addItem("RIFE 4.26", "rife")
        self.interpolator.addItem("NVIDIA Frame Generation (RTX)", "nvvfx")
        self.interp_mode = QComboBox()
        for m in ("LOW", "MEDIUM", "HIGH"):
            self.interp_mode.addItem(m.capitalize(), m)
        g_rife = QGroupBox("Frame interpolation")
        f = QFormLayout(g_rife)
        f.addRow("Multiplier", self.rife)
        f.addRow("Backend", self.interpolator)
        f.addRow("NVIDIA quality", self.interp_mode)

        # --- encode ---
        self.encoder = QComboBox(editable=True)
        self.encoder.addItems(env.encoders)
        self.preset = QComboBox(editable=True)
        self.cq = QSpinBox(minimum=0, maximum=63)
        self.cq.setToolTip("Lower = better quality, bigger file")
        g_enc = QGroupBox("Encode (AV1)")
        f = QFormLayout(g_enc)
        f.addRow("Encoder", self.encoder)
        f.addRow("Preset", self.preset)
        f.addRow("Quality (CQ/CRF)", self.cq)

        # --- advanced ---
        self.device = QLineEdit()
        self.fp16 = QCheckBox("Half precision (fp16)")
        self.rife_weights = PathEdit("open", "RIFE weights (*.pkl)")
        self.temp_dir = PathEdit("dir", placeholder="(output folder)")
        self.verbose = QCheckBox("Verbose log")
        g_adv = QGroupBox("Advanced")
        g_adv.setCheckable(True)
        g_adv.setChecked(False)
        adv_body = QWidget()
        f = QFormLayout(adv_body)
        f.setContentsMargins(0, 0, 0, 0)
        f.addRow("Device", self.device)
        f.addRow(self.fp16)
        f.addRow("RIFE weights", self.rife_weights)
        f.addRow("Temp folder", self.temp_dir)
        f.addRow(self.verbose)
        QVBoxLayout(g_adv).addWidget(adv_body)
        adv_body.setVisible(False)
        g_adv.toggled.connect(adv_body.setVisible)

        self.issues = QLabel()
        self.issues.setWordWrap(True)
        self.issues.setTextFormat(Qt.RichText)

        body = QWidget()
        v = QVBoxLayout(body)
        for w in (self.header, g_out, g_mos, g_up, g_rife, g_enc, g_adv, self.issues):
            v.addWidget(w)
        v.addStretch(1)
        self._groups = [g_out, g_mos, g_up, g_rife, g_enc, g_adv]
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(body)
        scroll.setFrameShape(QScrollArea.NoFrame)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        # Wire every edit to one handler.
        for sig in (self.output.textChanged, self.mosaic.toggled, self.lada_model.textChanged,
                    self.detect_model.textChanged, self.max_clip.valueChanged,
                    self.upscale.currentIndexChanged, self.upscaler.currentIndexChanged,
                    self.upscale_model.textChanged, self.tile.valueChanged,
                    self.compile.toggled, self.rife.currentIndexChanged,
                    self.interpolator.currentIndexChanged,
                    self.interp_mode.currentIndexChanged,
                    self.encoder.currentTextChanged, self.preset.currentTextChanged,
                    self.cq.valueChanged, self.device.textChanged, self.fp16.toggled,
                    self.rife_weights.textChanged, self.temp_dir.textChanged,
                    self.verbose.toggled):
            sig.connect(self._on_edit)
        self.encoder.currentTextChanged.connect(self._refresh_presets)

        self.set_values(default_settings(), None, None, None, header="Defaults for new files")

    # ----------------------------------------------------------------- binding
    def set_values(self, s: dict, inp: Path | None, out: Path | None, info,
                   header: str = "", read_only: bool = False,
                   output_editable: bool = True, other_outputs: set[Path] = frozenset()) -> None:
        s = normalize_settings(s)
        self._loading = True
        try:
            self._input, self._info, self._other_outputs = inp, info, set(other_outputs)
            self.header.setText(header)
            self.output.setText(str(out) if out else "")
            self.output.setEnabled(output_editable and out is not None)
            self.mosaic.setChecked(not s["skip_mosaic"])
            self.lada_model.setText(s["lada_model"])
            self.detect_model.setText(s["detect_model"])
            self.max_clip.setValue(int(s["max_clip_length"]))
            _set_combo_data(self.upscale, int(s["upscale"]))
            _set_combo_data(self.upscaler, s["upscaler"])
            self.upscale_model.setText(s["upscale_model"] or "")
            self.tile.setValue(int(s["upscale_tile"]))
            self.compile.setChecked(bool(s["compile"]))
            _set_combo_data(self.rife, int(s["rife_multiplier"]))
            _set_combo_data(self.interpolator, s["interpolator"])
            _set_combo_data(self.interp_mode, s["interp_mode"])
            self.encoder.setCurrentText(s["encoder"])
            self._refresh_presets()
            self.preset.setCurrentText(str(s["encoder_preset"]))
            self.cq.setValue(int(s["encode_cq"]))
            self.device.setText(s["device"])
            self.fp16.setChecked(bool(s["fp16"]))
            self.rife_weights.setText(s["rife_weights"] or "")
            self.temp_dir.setText(s["temp_dir"] or "")
            self.verbose.setChecked(bool(s["verbose"]))
            for g in self._groups:
                g.setEnabled(not read_only)
        finally:
            self._loading = False
        self._refresh_derived()

    def values(self) -> dict:
        return normalize_settings({
            "skip_mosaic": not self.mosaic.isChecked(),
            "lada_model": self.lada_model.text(),
            "detect_model": self.detect_model.text(),
            "max_clip_length": self.max_clip.value(),
            "upscale": self.upscale.currentData(),
            "upscaler": self.upscaler.currentData(),
            "upscale_model": self.upscale_model.text() or None,
            "upscale_tile": self.tile.value(),
            "compile": self.compile.isChecked(),
            "rife_multiplier": self.rife.currentData(),
            "interpolator": self.interpolator.currentData(),
            "interp_mode": self.interp_mode.currentData(),
            "encoder": self.encoder.currentText().strip(),
            "encoder_preset": self.preset.currentText().strip(),
            "encode_cq": self.cq.value(),
            "device": self.device.text().strip() or "cuda",
            "fp16": self.fp16.isChecked(),
            "rife_weights": self.rife_weights.text(),
            "temp_dir": self.temp_dir.text() or None,
            "verbose": self.verbose.isChecked(),
        })

    def output_path(self) -> Path | None:
        t = self.output.text()
        return Path(t) if t else None

    # ---------------------------------------------------------------- internal
    def _refresh_presets(self) -> None:
        cur = self.preset.currentText()
        enc = self.encoder.currentText().strip()
        if enc == "av1_nvenc":
            items = [f"p{i}" for i in range(1, 8)]
            tip = "p1 fastest … p7 best quality"
        elif enc == "libsvtav1":
            items = [str(i) for i in range(0, 14)]
            tip = "0 slowest/best … 13 fastest"
        else:
            items = [str(i) for i in range(0, 9)]
            tip = "cpu-used: 0 slowest/best … 8 fastest"
        was = self._loading
        self._loading = True
        self.preset.clear()
        self.preset.addItems(items)
        self.preset.setToolTip(tip)
        if not was:
            # Encoder changed by the user: keep the value if it still fits.
            self.preset.setCurrentText(cur if cur in items else ("p4" if enc == "av1_nvenc" else "6"))
        self._loading = was

    def _on_edit(self, *_):
        if self._loading:
            return
        self._refresh_derived()
        self.changed.emit()

    def _refresh_derived(self) -> None:
        s = self.values()
        up_on = int(s["upscale"]) > 1
        esr = s["upscaler"] == "realesrgan"
        self.upscaler.setEnabled(up_on)
        interp_on = int(s["rife_multiplier"]) > 1
        self.interpolator.setEnabled(interp_on)
        self.interp_mode.setEnabled(interp_on and s["interpolator"] == "nvvfx")
        self.upscale_model.setEnabled(up_on and esr)
        self.tile.setEnabled(up_on and esr)
        self.compile.setEnabled(up_on and esr and self.env.triton)
        mos = self.mosaic.isChecked()
        for w in (self.lada_model, self.detect_model, self.max_clip):
            w.setEnabled(mos)

        info = self._info
        if info is not None:
            f = int(s["upscale"])
            m = int(s["rife_multiplier"])
            self.summary.setText(
                f"{info.width}×{info.height} @ {float(info.fps_exact):.3f} fps → "
                f"<b>{info.width * f}×{info.height * f} @ {float(info.fps_exact) * m:.3f} fps</b>"
                f", ~{info.frame_count * m:,} frames")
        else:
            self.summary.setText("<i>(select a file to see the result size)</i>")

        errors, warns = validate(s, self._input, self.output_path(), self.env, self._other_outputs)
        lines = [f"<span style='color:#d33'>✖ {e}</span>" for e in errors]
        lines += [f"<span style='color:#b80'>⚠ {w}</span>" for w in warns]
        self.issues.setText("<br>".join(lines))
        self.issues.setVisible(bool(lines))


class PresetBar(QWidget):
    """Preset picker: load / save-as / delete, plus apply-to-all-pending."""

    load_requested = Signal(dict)
    save_requested = Signal(str)
    delete_requested = Signal(str)
    apply_all_requested = Signal()

    def __init__(self):
        super().__init__()
        self.combo = QComboBox()
        self.combo.setMinimumContentsLength(14)
        self.combo.setToolTip("Presets")
        load = QPushButton("Load")
        save = QPushButton("Save as…")
        delete = QPushButton("Delete")
        self.apply_all = QPushButton("Apply to all pending")
        self.apply_all.setToolTip("Copy these settings to every pending job in the queue")
        load.clicked.connect(lambda: self.combo.currentData() and
                             self.load_requested.emit(self.combo.currentData()))
        save.clicked.connect(self._save)
        delete.clicked.connect(lambda: self.combo.currentIndex() > 0 and
                               self.delete_requested.emit(self.combo.currentText()))
        self.apply_all.clicked.connect(self.apply_all_requested)
        self.combo.setMinimumContentsLength(8)
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        top = QHBoxLayout()
        top.addWidget(QLabel("Preset"))
        top.addWidget(self.combo, 1)
        for b in (load, save, delete):
            top.addWidget(b)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(self.apply_all)

    def set_presets(self, presets: dict[str, dict]) -> None:
        cur = self.combo.currentText()
        self.combo.clear()
        self.combo.addItem("Default", default_settings())
        for name in sorted(presets):
            self.combo.addItem(name, presets[name])
        i = self.combo.findText(cur)
        if i >= 0:
            self.combo.setCurrentIndex(i)

    def _save(self) -> None:
        from PySide6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(self, "Save preset", "Preset name:",
                                        text=self.combo.currentText()
                                        if self.combo.currentIndex() > 0 else "")
        name = name.strip()
        if ok and name and name != "Default":
            self.save_requested.emit(name)

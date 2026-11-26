"""Job / settings data model and persistence (no Qt widgets here)."""

from __future__ import annotations

import dataclasses
import itertools
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from ..config import RunConfig

# Settings = every RunConfig field except per-job I/O and the dry-run switch.
_EXCLUDED = {"input", "output", "dry_run"}
_PATH_KEYS = {"upscale_model", "rife_weights", "temp_dir"}


def _field_default(f: dataclasses.Field):
    if f.default is not dataclasses.MISSING:
        return f.default
    return f.default_factory()  # type: ignore[misc]


def default_settings() -> dict:
    out = {}
    for f in dataclasses.fields(RunConfig):
        if f.name in _EXCLUDED:
            continue
        v = _field_default(f)
        out[f.name] = str(v) if isinstance(v, Path) else v
    return out


SETTING_KEYS = tuple(default_settings())


def normalize_settings(s: dict) -> dict:
    """Fill missing keys with defaults and drop unknown ones (old saved files)."""
    base = default_settings()
    base.update({k: v for k, v in s.items() if k in base})
    return base


def settings_to_args(s: dict) -> list[str]:
    """Settings dict -> CLI arguments (without --input/--output)."""
    args: list[str] = []
    for key in SETTING_KEYS:
        v = s.get(key)
        flag = "--" + key.replace("_", "-")
        if key == "fp16":
            args.append("--fp16" if v else "--no-fp16")
        elif isinstance(v, bool):
            if v:
                args.append(flag)
        elif v is None or v == "":
            continue
        else:
            args += [flag, str(v)]
    return args


def settings_to_config(s: dict, input: Path, output: Path) -> RunConfig:
    kw = {}
    for k, v in normalize_settings(s).items():
        if k in _PATH_KEYS:
            v = Path(v) if v else None
        kw[k] = v
    if kw.get("rife_weights") is None:
        kw.pop("rife_weights")
    return RunConfig(input=Path(input), output=Path(output), **kw)


def settings_summary(s: dict) -> str:
    parts = ["lada" if not s.get("skip_mosaic") else "no-mosaic"]
    if int(s.get("upscale", 1)) > 1:
        parts.append(f"{s.get('upscaler')} {s.get('upscale')}x")
    if int(s.get("rife_multiplier", 1)) > 1:
        name = "NVIDIA FG" if s.get("interpolator") == "nvvfx" else "RIFE"
        parts.append(f"{name} {s.get('rife_multiplier')}x")
    parts.append(f"{s.get('encoder')} q{s.get('encode_cq')}")
    return " · ".join(parts)


def default_output(inp: Path) -> Path:
    return inp.parent / f"{inp.stem}_restored.mp4"


class Status(str, Enum):
    PENDING = "Pending"
    CHECKING = "Checking"
    RUNNING = "Running"
    DONE = "Done"
    FAILED = "Failed"
    CANCELLED = "Cancelled"

    @property
    def editable(self) -> bool:
        return self in (Status.PENDING, Status.FAILED, Status.CANCELLED)

    @property
    def active(self) -> bool:
        return self in (Status.CHECKING, Status.RUNNING)


_ids = itertools.count(1)


@dataclass
class Job:
    input: Path
    output: Path
    settings: dict
    id: int = field(default_factory=lambda: next(_ids))
    status: Status = Status.PENDING
    info: object | None = None          # io.ffprobe.VideoInfo once probed
    probe_error: str | None = None
    phase: str = ""
    done: int = 0
    total: int = 0
    fps: float = 0.0
    eta: float | None = None
    elapsed: float = 0.0
    message: str = ""                   # error / result summary
    checks: list[dict] = field(default_factory=list)
    log: list[str] = field(default_factory=list)

    MAX_LOG = 5000

    def add_log(self, line: str) -> None:
        self.log.append(line)
        if len(self.log) > self.MAX_LOG:
            del self.log[: len(self.log) - self.MAX_LOG]

    def reset_progress(self) -> None:
        self.phase, self.done, self.total = "", 0, 0
        self.fps, self.eta, self.elapsed, self.message = 0.0, None, 0.0, ""

    @property
    def fraction(self) -> float:
        return self.done / self.total if self.total else 0.0

    def to_json(self) -> dict:
        status = Status.PENDING if self.status.active else self.status
        return {"input": str(self.input), "output": str(self.output),
                "settings": self.settings, "status": status.value,
                "message": self.message}

    @classmethod
    def from_json(cls, d: dict) -> "Job":
        job = cls(Path(d["input"]), Path(d["output"]), normalize_settings(d.get("settings", {})))
        try:
            job.status = Status(d.get("status", "Pending"))
        except ValueError:
            job.status = Status.PENDING
        job.message = d.get("message", "")
        return job


class Store:
    """JSON-file persistence: last-used settings, named presets, the queue."""

    def __init__(self, path: Path):
        self.path = path
        self.last: dict = default_settings()
        self.presets: dict[str, dict] = {}
        self.queue: list[dict] = []
        self.geometry: str | None = None
        self.load()

    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.last = normalize_settings(data.get("last", {}))
        self.presets = {k: normalize_settings(v) for k, v in data.get("presets", {}).items()}
        self.queue = data.get("queue", [])
        self.geometry = data.get("geometry")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "last": self.last, "presets": self.presets,
            "queue": self.queue, "geometry": self.geometry,
        }, indent=2), encoding="utf-8")
        tmp.replace(self.path)

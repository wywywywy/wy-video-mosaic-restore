# wy-video-mosaic-restore

## TL;DR

You need an NVIDIA GPU, Python 3.11+, and `ffmpeg` on PATH (`winget install ffmpeg`
on Windows). Then, from the repo root:

**Windows**

```
.\setup.ps1
.\venv\Scripts\Activate.ps1
wy-video-mosaic-restore-gui
```

**Linux**

```
./setup.sh
source venv/bin/activate
wy-video-mosaic-restore-gui
```

Drop your videos onto the window and click **Start queue**. The defaults (mosaic
removal, 2x upscale, 2x frame rate, AV1) are a good starting point. To try
settings on a short clip first, select a video and click **Preview…**. Each
output is saved next to its source as `<name>_restored.mp4`.

The rest of this README covers the details and the command-line version.

---

A script to remove mosaic and upscale (e.g. 1080p to 4k) and frame interpolate (e.g. 30fps to 60fps) a video file.

It takes a video and runs, in a single pass:

```
mosaic removal (lada) -> upscale (nvidia-vfx or Real-ESRGAN) -> frame interpolation (nvidia-vfx or RIFE 4.26) -> AV1 encode
```

Frames flow one at a time with constant memory (no whole-video buffering, no
intermediate video files), so a 100k-frame movie uses the same RAM as a short
clip. Decode happens once, encode happens once. Original audio is remuxed back in.

The mosaic detection & removal are done by [Lada](https://github.com/ladaapp/lada).

The upscaling is pluggable. The default backend is [NVIDIA VFX](https://pypi.org/project/nvidia-vfx/) (NVIDIA Video Super Resolution). For (slightly) higher quality you can use [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (and other ESRGAN-family models) with `--upscaler realesrgan`. See [Upscalers](#upscalers) below.

The frame interpolation is pluggable. The default backend is NVIDIA VFX Frame Generation (RTX only; falls back to RIFE if it fails to load). [RIFE 4.26](https://github.com/hzwer/Practical-RIFE) is available with `--interpolator rife`.

## Requirements

- NVIDIA GPU and a recent driver on Windows or Linux (but not WSL2, see [Platform Notes](#platform-notes) below)
- Python 3.11+.
- `ffmpeg` and `ffprobe` on PATH, built with `av1_nvenc` support (see below).
- The Python dependencies are installed by the steps below.

If you need to install the latest ffmpeg with `av1_nvenc` support:

- On **Windows**, install with `winget install ffmpeg`.
- On **Linux**, grab a current static build from [BtbN](https://github.com/BtbN/FFmpeg-Builds/releases).

## Installation

### Quick setup (recommended)

From the repo root, run the setup script for your OS. It completes all the steps for you:

```
.\setup.ps1     # Windows
./setup.sh      # Linux
```

When it finishes, activate the environment (`.\venv\Scripts\Activate.ps1` on Windows,
`source venv/bin/activate` on Linux) and skip to [Verify](#6-verify).

### Manual setup

Prefer to do it by hand? Run the steps below from the repo root.

### 1. Create and activate a virtual environment

```
python -m venv venv
.\venv\Scripts\Activate.ps1     # Windows
source venv/bin/activate        # Linux
```

### 2. Install PyTorch (CUDA build)

Install torch and torchvision from the index matching your CUDA version (cu130
shown).

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

### 3. Install this package and its remaining dependencies

```
pip install -e .
```

This pulls all the required modules from PyPI, and installs the `wy-video-mosaic-restore` console script.

### 4. Get lada (mosaic removal) and its weights

Clone the lada sub-repo into `./lada`:

```
git clone https://github.com/ladaapp/lada.git
```

And download the two model files and place them in the `./lada/model_weights/` directory:

- https://huggingface.co/ladaapp/lada/resolve/main/lada_mosaic_detection_model_v4_fast.pt
- https://huggingface.co/ladaapp/lada/resolve/main/lada_mosaic_restoration_model_generic_v1.2.pth

### 5. (Optional) Higher-quality upscaler weights

The default upscaler (`nvvfx`) needs no weights. For better quality, use a
Real-ESRGAN / ESRGAN-family model: download a `.pth` and select it at runtime
with `--upscaler realesrgan --upscale-model PATH`. For example the official
[RealESRGAN_x4plus.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth).
The model code is vendored, so only the `.pth` is needed. See
[Upscalers](#upscalers) for compatible models.

### 6. Verify

```
wy-video-mosaic-restore --input your_video.mp4 --dry-run
```

This probes the input, prints the planned pipeline, and runs preflight checks
without doing any work. The checks confirm your install is actually usable:
ffmpeg has the chosen encoder (e.g. `av1_nvenc`), PyTorch sees a CUDA GPU, and
the lada / RIFE / upscaler model weights are present. It exits non-zero if any
check fails, so it doubles as an install test.

## Usage

```
wy-video-mosaic-restore --input INPUT [options]
```

Examples:

```
# Default: mosaic removal + 2x upscale + 2x interpolation, AV1 CQ 24 (p4)
wy-video-mosaic-restore --input movie.mp4

# Print the plan and exit, do nothing
wy-video-mosaic-restore --input movie.mp4 --dry-run

# Upscale + interpolate only, skip mosaic removal
wy-video-mosaic-restore --input clip.mp4 --skip-mosaic

# Higher quality upscaling with Real-ESRGAN instead of nvidia-vfx
wy-video-mosaic-restore --input clip.mp4 --upscale 4 \
    --upscaler realesrgan --upscale-model RealESRGAN_x4plus.pth

# Higher quality encode, no interpolation
wy-video-mosaic-restore --input clip.mp4 --rife-multiplier 1 --encode-cq 20

# Software AV1 (better quality per bit, slower) instead of NVENC.
# Use libsvtav1 if your ffmpeg has it, otherwise libaom-av1.
wy-video-mosaic-restore --input clip.mp4 --encoder libaom-av1 --encoder-preset 6
```

### Options

| Option                      | Default                | Description                                                                 |
| --------------------------- | ---------------------- | --------------------------------------------------------------------------- |
| `--input PATH`              | required               | Source video                                                                |
| `--output PATH`             | `<input>_restored.mp4` | Output file                                                                 |
| `--upscale {1,2,3,4}`       | 2                      | Upscale factor (1 = skip)                                                   |
| `--upscaler NAME`           | `nvvfx`                | Upscale backend: `nvvfx` or `realesrgan`                                    |
| `--upscale-model PATH`      | none                   | Weights for `realesrgan` (an ESRGAN-family `.pth`)                          |
| `--upscale-tile INT`        | 0                      | Tile size to bound VRAM (0 = no tiling)                                     |
| `--compile`                 | off                    | torch.compile the upscaler (~15% faster; needs triton, ~20s warmup)         |
| `--rife-multiplier {1,2,4}` | 2                      | Interpolation factor (1 = skip)                                             |
| `--interpolator NAME`       | `nvvfx`                | Interpolation backend: `nvvfx` (NVIDIA Frame Generation) or `rife`          |
| `--interp-mode MODE`        | `HIGH`                 | nvvfx interpolation quality: `LOW`, `MEDIUM`, `HIGH`                        |
| `--encode-cq INT`           | 24                     | AV1 quality, lower = better                                                 |
| `--encoder NAME`            | `av1_nvenc`            | Video encoder (`av1_nvenc`, `libaom-av1`, `libsvtav1` if built)             |
| `--encoder-preset NAME`     | `p4`                   | Encoder preset (nvenc `p1`-`p7`; aom/svt `0`-`8`)                           |
| `--lada-model NAME/PATH`    | `basicvsrpp-v1.2`      | Mosaic restoration model                                                    |
| `--detect-model NAME/PATH`  | `v4-fast`              | Mosaic detection model                                                      |
| `--skip-mosaic`             | off                    | Skip the lada stage                                                         |
| `--max-clip-length INT`     | 180                    | lada clip buffer (temporal stability vs memory)                             |
| `--device STR`              | `cuda`                 | Torch device                                                                |
| `--fp16 / --no-fp16`        | on                     | Half precision for the models                                               |
| `--rife-weights PATH`       | `rife/flownet.pkl`     | RIFE weights                                                                |
| `--temp-dir PATH`           | output dir             | Scratch dir for the intermediate video                                      |
| `--dry-run`                 | off                    | Probe, print plan, exit                                                     |
| `--verbose`                 | off                    | Verbose logging (prints the ffmpeg command)                                 |
| `--clip-start SECONDS`      | none                   | Process only a short clip from here (preview); output `<input>_preview.mp4` |
| `--clip-duration SECONDS`   | 2                      | Clip length for `--clip-start`                                              |
| `--progress-json`           | off                    | JSON-lines events on stdout instead of a progress bar (for tools)           |
| `--cancel-file PATH`        | none                   | Cancel cleanly once this file exists                                        |
| `--parent-pid PID`          | none                   | Cancel cleanly if this process exits                                        |

The output frame rate is `source_fps * rife-multiplier`. Audio duration is
unchanged, and interpolation is tail-padded so the output video duration matches
the source, keeping A/V in sync.

## GUI

A desktop GUI (PySide6) wraps the CLI with a batch queue and a before/after
preview:

```
wy-video-mosaic-restore-gui          # or: python -m video_restore.gui
```

The setup scripts install it. After a manual setup, add it with `pip install -e ".[gui]"`.

- **Queue**: drop files or folders onto the window (or _Add files_). Jobs run
  one at a time; _Skip current_ cancels the running job and moves on, _Stop_
  cancels it and halts the queue. The queue, your last settings and presets are
  saved between sessions.
- **Settings**: every CLI option, per job. Select several jobs to edit them
  together, or use _Apply to all pending_. Invalid combinations (e.g.
  Real-ESRGAN without a model, missing weights, two jobs writing the same file)
  are flagged and block that job from starting.
- **Checks**: each job runs the `--dry-run` preflight before it starts; _Run
  checks_ does it on demand. Results show in the _Details_ tab, along with the
  plan and the live frames / fps / ETA.
- **Preview** (Ctrl+P or double-click a job): scrub to a position, render a
  short clip with the job's current settings, then compare source and result
  with a wipe or side-by-side view (wheel to zoom, right-drag to pan).

Each job runs as a separate `python -m video_restore.cli` process, so a CUDA
crash can't take the GUI down and VRAM is fully released between jobs. Closing
the GUI cancels the running job cleanly.

## How it works

| Stage          | Component            | Notes                                                    |
| -------------- | -------------------- | -------------------------------------------------------- |
| Mosaic removal | lada `FrameRestorer` | Decodes internally, yields restored frames one at a time |
| Upscale        | pluggable backend    | `nvvfx` or `realesrgan`; stays on GPU (see Upscalers)    |
| Interpolation  | pluggable backend    | `nvvfx` (default) or RIFE 4.26 (vendored); stays on GPU  |
| Encode         | ffmpeg `av1_nvenc`   | rgb24 piped in; 10-bit 4:2:0, BT.709-tagged output       |
| Audio          | ffmpeg `-c:a copy`   | Remuxed from the original in a final pass                |

lada produces CPU BGR frames; everything between upscale and RIFE stays on the
GPU as RGB float tensors. The only host copy is at the encoder pipe.

## Upscalers

The upscale stage is pluggable. Backends live in
`video_restore/stages/upscalers/` and are selected with `--upscaler`:

- **`nvvfx`** (default) -- NVIDIA Video Super Resolution. Fast, no weights to
  download, but slightly lower quality. Supports up to 4x. Degrades to upscale-off if
  nvvfx fails to load.
- **`realesrgan`** -- ESRGAN-family models (RRDBNet). Slightly higher quality. Pass a
  weights file with `--upscale-model`, e.g. the official
  [RealESRGAN_x4plus.pth](https://github.com/xinntao/Real-ESRGAN/releases). The
  same backend loads any ESRGAN-family `.pth` -- both the new Real-ESRGAN layout
  (x4plus, x4plus-anime-6B, x2plus, ...) and the old ESRGAN layout used by many
  community models (4x-UltraSharp, etc); the scale and block count are inferred
  from the checkpoint (old-layout models must be 4x). The model runs at its
  native scale (x2/x4) and is resized to the requested `--upscale` factor. Use
  `--upscale-tile N` (e.g. 256) to bound VRAM on large frames. Browse
  [OpenModelDB](https://openmodeldb.info/) to find one for your needs.

```
# Real-ESRGAN x4 upscale, no interpolation
wy-video-mosaic-restore --input clip.mp4 --upscale 4 \
    --upscaler realesrgan --upscale-model RealESRGAN_x4plus.pth
```

To add a backend, drop a module in `video_restore/stages/upscalers/` exposing
`build(...) -> Upscaler` (input/output: `(1,3,H,W)` float[0,1] CUDA RGB scaled by
`factor`) and register it in that package's `_BUILDERS`.

### Performance

The `realesrgan` backend is the heaviest stage. It always runs in `channels_last`
(NHWC) memory format, which is ~25% faster on tensor cores at no quality cost.
Add `--compile` for ~15% more (torch.compile). It needs Triton, installed via
the optional extra `pip install -e ".[compile]"` (pulls `triton-windows` on
Windows; Triton ships with torch on Linux), and adds a one-time ~20s warmup, so
it pays off on long videos, not short clips. A lighter model
(e.g. `RealESRGAN_x4plus-anime-6B`, 6 blocks vs 23) is also much faster if its
look suits your content.

## Platform notes

Windows and Linux are both targeted. The only platform-sensitive component is
nvidia-vfx: its binaries crash under WSL2 (use native Windows or native Linux).
If nvvfx fails to load, the run continues with upscaling skipped.

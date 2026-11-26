#!/usr/bin/env bash
# setup.sh - one-time setup for wy-video-mosaic-restore (Linux)
# Run from the repo root:  ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"

# Edit this if your CUDA version differs (see https://pytorch.org).
CUDA_INDEX="https://download.pytorch.org/whl/cu130"

# 1. Virtual environment
if [ ! -d venv ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi
PY=venv/bin/python

# 2. PyTorch (CUDA build)
echo "Installing PyTorch..."
"$PY" -m pip install --upgrade pip
"$PY" -m pip install torch torchvision --index-url "$CUDA_INDEX"

# 3. This package and its dependencies (plus the GUI)
echo "Installing wy-video-mosaic-restore..."
"$PY" -m pip install -e ".[gui]"

# 4. lada (mosaic removal) and its weights
[ -d lada ] || git clone https://github.com/ladaapp/lada.git
mkdir -p lada/model_weights

download() {
    local url=$1 dest=$2
    if [ ! -f "$dest" ]; then
        echo "Downloading $(basename "$dest")..."
        curl -L "$url" -o "$dest"
    fi
}
base="https://huggingface.co/ladaapp/lada/resolve/main"
download "$base/lada_mosaic_detection_model_v4_fast.pt"         lada/model_weights/lada_mosaic_detection_model_v4_fast.pt
download "$base/lada_mosaic_restoration_model_generic_v1.2.pth" lada/model_weights/lada_mosaic_restoration_model_generic_v1.2.pth

echo ""
echo "Setup complete. Activate the environment with:"
echo "    source venv/bin/activate"
echo "Then start the GUI with:"
echo "    wy-video-mosaic-restore-gui"

# setup.ps1 - one-time setup for wy-video-mosaic-restore (Windows)
# Run from a PowerShell prompt in the repo root:  .\setup.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Edit this if your CUDA version differs (see https://pytorch.org).
$CudaIndex = "https://download.pytorch.org/whl/cu130"

# 1. Virtual environment
if (-not (Test-Path venv)) {
    Write-Host "Creating virtual environment..."
    python -m venv venv
}
$py = ".\venv\Scripts\python.exe"

# 2. PyTorch (CUDA build)
Write-Host "Installing PyTorch..."
& $py -m pip install --upgrade pip
& $py -m pip install torch torchvision --index-url $CudaIndex

# 3. This package and its dependencies (plus the GUI)
Write-Host "Installing wy-video-mosaic-restore..."
& $py -m pip install -e ".[gui]"

# 4. lada (mosaic removal) and its weights
if (-not (Test-Path lada)) {
    Write-Host "Cloning lada..."
    git clone https://github.com/ladaapp/lada.git
}
New-Item -ItemType Directory -Force -Path lada\model_weights | Out-Null

$weights = @{
    "lada_mosaic_detection_model_v4_fast.pt"         = "https://huggingface.co/ladaapp/lada/resolve/main/lada_mosaic_detection_model_v4_fast.pt"
    "lada_mosaic_restoration_model_generic_v1.2.pth" = "https://huggingface.co/ladaapp/lada/resolve/main/lada_mosaic_restoration_model_generic_v1.2.pth"
}
foreach ($name in $weights.Keys) {
    $dest = "lada\model_weights\$name"
    if (-not (Test-Path $dest)) {
        Write-Host "Downloading $name..."
        Invoke-WebRequest -Uri $weights[$name] -OutFile $dest
    }
}

Write-Host ""
Write-Host "Setup complete. Activate the environment with:"
Write-Host "    .\venv\Scripts\Activate.ps1"
Write-Host "Then start the GUI with:"
Write-Host "    wy-video-mosaic-restore-gui"

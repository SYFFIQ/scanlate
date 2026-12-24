<#
.SYNOPSIS
    Bootstrap installer for Scanlate on Windows.
.DESCRIPTION
    Creates .venv, installs CUDA (or CPU) PyTorch and Scanlate with vision + UI extras,
    and optionally sets up isolated worker venvs (.venv-tools, .venv-ko) or pulls Ollama models.
.EXAMPLE
    .\scripts\install.ps1
    .\scripts\install.ps1 -Tools -PullModels
    .\scripts\install.ps1 -CpuOnly
#>
[CmdletBinding()]
param(
    [switch]$CpuOnly,
    [string]$CudaIndex = "cu128",
    [switch]$Tools,
    [switch]$Korean,
    [switch]$PullModels,
    [switch]$Dev
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Find-Python {
    foreach ($candidate in @(
        @{ Exe = "py"; Args = @("-3.12") },
        @{ Exe = "py"; Args = @("-3.11") },
        @{ Exe = "py"; Args = @("-3.10") },
        @{ Exe = "python"; Args = @() }
    )) {
        if (Get-Command $candidate.Exe -ErrorAction SilentlyContinue) {
            $ver = & $candidate.Exe @($candidate.Args + @("-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")) 2>$null
            if ($LASTEXITCODE -eq 0 -and $ver -match "^3\.(1[0-9]|[2-9][0-9])$") {
                return @{ Exe = $candidate.Exe; Args = $candidate.Args; Version = $ver.Trim() }
            }
        }
    }
    throw "Python 3.10+ (recommended: 3.12) was not found on PATH. Install Python 3.12 from https://www.python.org/downloads/ and re-run."
}

function Has-NvidiaGpu {
    if ($CpuOnly) { return $false }
    if (-not (Get-Command "nvidia-smi" -ErrorAction SilentlyContinue)) { return $false }
    & nvidia-smi -L 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Install-Torch([string]$VenvPython, [bool]$UseCuda) {
    if ($UseCuda) {
        $indexUrl = "https://download.pytorch.org/whl/$CudaIndex"
        Write-Host "Installing PyTorch with CUDA ($CudaIndex)..."
        & $VenvPython -m pip install --upgrade torch torchvision --index-url $indexUrl
    } else {
        Write-Host "Installing CPU-only PyTorch..."
        & $VenvPython -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cpu
    }
    if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed." }
}

$py = Find-Python
$useCuda = Has-NvidiaGpu
Write-Step "Using Python $($py.Version) ($($py.Exe) $($py.Args -join ' ')) | GPU mode: $(if ($useCuda) { "CUDA ($CudaIndex)" } else { "CPU" })"

# 1. Main venv (.venv)
$venvDir = Join-Path $RepoRoot ".venv"
$venvPy = Join-Path $venvDir "Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Step "Creating virtual environment (.venv)"
    & $py.Exe @($py.Args + @("-m", "venv", $venvDir))
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv." }
}

Write-Step "Upgrading pip and installing PyTorch in .venv"
& $venvPy -m pip install --upgrade pip
Install-Torch $venvPy $useCuda

$extras = if ($Dev) { "vision,ui,eval,dev" } else { "vision,ui" }
Write-Step "Installing Scanlate ($extras)"
& $venvPy -m pip install -e ".[$extras]"
if ($LASTEXITCODE -ne 0) { throw "Scanlate installation failed." }

# 2. Optional .venv-tools (Magi v2, xCOMET-XL, MetricX-24 on transformers 4)
if ($Tools) {
    $toolsDir = Join-Path $RepoRoot ".venv-tools"
    $toolsPy = Join-Path $toolsDir "Scripts\python.exe"
    Write-Step "Setting up optional worker venv (.venv-tools)"
    if (-not (Test-Path $toolsPy)) {
        & $py.Exe @($py.Args + @("-m", "venv", $toolsDir))
        if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv-tools." }
    }
    & $toolsPy -m pip install --upgrade pip
    Install-Torch $toolsPy $useCuda
    & $toolsPy -m pip install -r (Join-Path $RepoRoot "requirements-tools.txt")
    if ($LASTEXITCODE -ne 0) { throw "Failed to install requirements-tools.txt." }
}

# 3. Optional .venv-ko (Korean PaddleOCR)
if ($Korean) {
    $koDir = Join-Path $RepoRoot ".venv-ko"
    $koPy = Join-Path $koDir "Scripts\python.exe"
    Write-Step "Setting up optional Korean OCR venv (.venv-ko)"
    if (-not (Test-Path $koPy)) {
        & $py.Exe @($py.Args + @("-m", "venv", $koDir))
        if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv-ko." }
    }
    & $koPy -m pip install --upgrade pip
    if ($useCuda) {
        & $koPy -m pip install paddlepaddle-gpu
    } else {
        & $koPy -m pip install paddlepaddle
    }
    & $koPy -m pip install "paddleocr>=3.0"
    if ($LASTEXITCODE -ne 0) { throw "Failed to install PaddleOCR in .venv-ko." }
}

# 4. Optional Ollama model pull & context window setup
if ($PullModels) {
    Write-Step "Configuring Ollama context window and pulling default models"
    if (-not (Get-Command "ollama" -ErrorAction SilentlyContinue)) {
        Write-Warning "Ollama was not found on PATH. Install it from https://ollama.com and pull qwen3.5:9b and gemma4:e4b manually."
    } else {
        setx OLLAMA_CONTEXT_LENGTH 16384 | Out-Null
        foreach ($model in @("qwen3.5:9b", "gemma4:e4b")) {
            Write-Host "Pulling $model..."
            & ollama pull $model
        }
        Write-Host "Note: Restart Ollama from the system tray so OLLAMA_CONTEXT_LENGTH=16384 takes effect." -ForegroundColor Yellow
    }
}

Write-Step "Running quick environment check"
& (Join-Path $venvDir "Scripts\scanlate.exe") doctor

Write-Host ""
Write-Host "Installation complete!" -ForegroundColor Green
Write-Host "  - Try the no-GPU demo:    .venv\Scripts\scanlate.exe demo"
Write-Host "  - Launch desktop app:     Launch Scanlate.bat"
Write-Host "  - Launch browser/LAN app: Launch Web UI.bat"
Write-Host "  - Optional LaMa cleaner weights: place anime-manga-big-lama.pt in models\"

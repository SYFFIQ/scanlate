#!/usr/bin/env bash
# Bootstrap installer for Scanlate on Linux / macOS.
# Usage: ./scripts/install.sh [--cpu] [--cuda-index cu128] [--tools] [--korean] [--pull-models] [--dev]
set -euo pipefail

CPU_ONLY=0
CUDA_INDEX="cu128"
TOOLS=0
KOREAN=0
PULL_MODELS=0
DEV=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu) CPU_ONLY=1; shift ;;
    --cuda-index) CUDA_INDEX="$2"; shift 2 ;;
    --tools) TOOLS=1; shift ;;
    --korean) KOREAN=1; shift ;;
    --pull-models) PULL_MODELS=1; shift ;;
    --dev) DEV=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--cpu] [--cuda-index cu128] [--tools] [--korean] [--pull-models] [--dev]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

find_python() {
  for cand in python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
        echo "$cand"
        return 0
      fi
    fi
  done
  echo "Error: Python 3.10+ (recommended: 3.12) not found." >&2
  exit 1
}

has_nvidia_gpu() {
  [[ "$CPU_ONLY" -eq 0 ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1
}

install_torch() {
  local venv_py="$1"
  if has_nvidia_gpu; then
    echo "==> Installing PyTorch with CUDA (${CUDA_INDEX})..."
    "$venv_py" -m pip install --upgrade torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_INDEX}"
  elif [[ "$(uname -s)" == "Darwin" ]]; then
    echo "==> Installing PyTorch for macOS..."
    "$venv_py" -m pip install --upgrade torch torchvision
  else
    echo "==> Installing CPU-only PyTorch..."
    "$venv_py" -m pip install --upgrade torch torchvision --index-url "https://download.pytorch.org/whl/cpu"
  fi
}

PYTHON="$(find_python)"
echo "==> Using $PYTHON ($("$PYTHON" --version))"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "==> Creating .venv"
  "$PYTHON" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
install_torch ".venv/bin/python"

EXTRAS="vision,ui"
if [[ "$DEV" -eq 1 ]]; then EXTRAS="vision,ui,eval,dev"; fi
echo "==> Installing Scanlate (${EXTRAS})"
.venv/bin/python -m pip install -e ".[${EXTRAS}]"

if [[ "$TOOLS" -eq 1 ]]; then
  echo "==> Setting up optional worker venv (.venv-tools)"
  [[ -x ".venv-tools/bin/python" ]] || "$PYTHON" -m venv .venv-tools
  .venv-tools/bin/python -m pip install --upgrade pip
  install_torch ".venv-tools/bin/python"
  .venv-tools/bin/python -m pip install -r requirements-tools.txt
fi

if [[ "$KOREAN" -eq 1 ]]; then
  echo "==> Setting up optional Korean OCR venv (.venv-ko)"
  [[ -x ".venv-ko/bin/python" ]] || "$PYTHON" -m venv .venv-ko
  .venv-ko/bin/python -m pip install --upgrade pip
  if has_nvidia_gpu; then
    .venv-ko/bin/python -m pip install paddlepaddle-gpu
  else
    .venv-ko/bin/python -m pip install paddlepaddle
  fi
  .venv-ko/bin/python -m pip install "paddleocr>=3.0"
fi

if [[ "$PULL_MODELS" -eq 1 ]]; then
  if command -v ollama >/dev/null 2>&1; then
    echo "==> Pulling default Ollama models..."
    ollama pull qwen3.5:9b
    ollama pull gemma4:e4b
    echo "Reminder: export OLLAMA_CONTEXT_LENGTH=16384 in your Ollama server environment."
  else
    echo "Warning: ollama not found on PATH. Install from https://ollama.com." >&2
  fi
fi

echo "==> Running environment check"
.venv/bin/scanlate doctor || true
echo ""
echo "Installation complete!"
echo "  - Demo (no GPU):     .venv/bin/scanlate demo"
echo "  - Desktop app:       .venv/bin/scanlate gui"
echo "  - Browser / LAN app: .venv/bin/scanlate ui"

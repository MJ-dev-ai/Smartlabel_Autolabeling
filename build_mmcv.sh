#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3.13}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"

if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
    echo "CUDA 12.8 nvcc를 찾을 수 없습니다: $CUDA_HOME/bin/nvcc" >&2
    echo "CUDA_HOME을 CUDA 12.8 경로로 지정하세요." >&2
    exit 1
fi

PYTHON_VERSION="$($PYTHON_BIN -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$PYTHON_VERSION" != "3.13" ]]; then
    echo "Python 3.13이 필요합니다. 현재 Python: $PYTHON_VERSION" >&2
    exit 1
fi

export CUDA_HOME
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$CUDA_HOME/lib64:$PATH"
export MMCV_WITH_OPS=1
export FORCE_CUDA=1

NVCC_TEXT="$($CUDA_HOME/bin/nvcc --version)"
if ! grep -q "release 12.8" <<< "$NVCC_TEXT"; then
    echo "CUDA 12.8 nvcc가 아닙니다:" >&2
    echo "$NVCC_TEXT" >&2
    exit 1
fi

if ! TORCH_CUDA="$($PYTHON_BIN -c 'import torch; print(torch.version.cuda or "")' 2>/dev/null)"; then
    echo "현재 Python 환경에 PyTorch가 설치되어 있지 않습니다. 먼저 cu128 PyTorch를 설치하세요." >&2
    exit 1
fi
if [[ "$TORCH_CUDA" != "12.8" ]]; then
    echo "PyTorch CUDA가 12.8이 아닙니다. 현재: $TORCH_CUDA" >&2
    exit 1
fi

"$PYTHON_BIN" tools/build_mmcv.py
echo "MMCV wheel 빌드가 완료되었습니다: .mmcv-build/wheels"

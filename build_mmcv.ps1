$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Python = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { "python" }
$CudaHome = if ($env:CUDA_HOME) {
    $env:CUDA_HOME
} elseif ($env:CUDA_PATH_V12_8) {
    $env:CUDA_PATH_V12_8
} else {
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
}

if (-not (Test-Path (Join-Path $CudaHome "bin\nvcc.exe"))) {
    throw "CUDA 12.8 nvcc를 찾을 수 없습니다: $CudaHome\bin\nvcc.exe`nCUDA_HOME을 CUDA 12.8 경로로 지정하세요."
}

$PythonVersion = & $Python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($PythonVersion.Trim() -ne "3.13") {
    throw "Python 3.13이 필요합니다. 현재 Python: $PythonVersion"
}

$env:CUDA_HOME = $CudaHome
$env:CUDA_PATH = $CudaHome
$env:Path = "$CudaHome\bin;$CudaHome\lib\x64;$env:Path"
$env:MMCV_WITH_OPS = "1"
$env:FORCE_CUDA = "1"

$NvccText = & nvcc --version | Out-String
if ($NvccText -notmatch "release 12\.8") {
    throw "CUDA 12.8 nvcc가 아닙니다.`n$NvccText"
}

$TorchCuda = & $Python -c "import torch; print(torch.version.cuda or '')" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "현재 Python 환경에 PyTorch가 설치되어 있지 않습니다. 먼저 cu128 PyTorch를 설치하세요."
}
if ($TorchCuda.Trim() -ne "12.8") {
    throw "PyTorch CUDA가 12.8이 아닙니다. 현재: $TorchCuda"
}

& $Python "tools\build_mmcv.py"
if ($LASTEXITCODE -ne 0) {
    throw "MMCV wheel 빌드에 실패했습니다."
}

Write-Host "MMCV wheel 빌드가 완료되었습니다: .mmcv-build\wheels"

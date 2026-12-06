[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$Uv = 'uv'
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$Python = (Resolve-Path -LiteralPath $Python).Path
$Source = (Resolve-Path -LiteralPath $Source).Path
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)

& $Python -c "import torch, torchvision; assert torch.__version__ == '2.9.1+rocm7.2.1' and torchvision.__version__ == '0.24.1+rocm7.2.1', 'Install the AMD ROCm 7.2.1 wheels first.'"
if ($LASTEXITCODE -ne 0) { throw 'The selected Python environment needs the AMD vision runtime.' }

$env:PYTORCH3D_NO_EXTENSION = '1'
& $Uv pip install --python $Python 'setuptools==80.9.0'
if ($LASTEXITCODE -ne 0) { throw "Installing setuptools exited with code $LASTEXITCODE." }
& $Uv pip install --python $Python --no-build-isolation-package pytorch3d -r "$repo/server/vision/requirements.txt"
if ($LASTEXITCODE -ne 0) { throw "Vision dependency installation exited with code $LASTEXITCODE." }

& $Python (Join-Path $PSScriptRoot 'prepare_native.py') $Source $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw "SAM 3D source preparation exited with code $LASTEXITCODE." }

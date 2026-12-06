[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('server', 'host', 'qwen', 'inkling', 'd1-cpu', 'd1-r9700')][string]$Target,
    [Parameter(Mandatory)][string]$ClangRoot,
    [Parameter(Mandatory)][string]$MsvcRoot,
    [string]$WindowsSdkRoot = 'C:\Program Files (x86)\Windows Kits\10',
    [string]$WindowsSdkVersion = '10.0.26100.0',
    [string]$RocmRoot,
    [string]$TorchRoot,
    [string]$Python,
    [string]$Cmake = 'cmake',
    [string]$Ninja = 'ninja',
    [string]$OutputDirectory,
    [int]$Jobs = 6
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Resolve-InputPath([string]$Path) {
    if (!$Path -or !(Test-Path -LiteralPath $Path)) { throw "Required path is missing: $Path" }
    (Resolve-Path -LiteralPath $Path).Path.Replace('\', '/')
}

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE" }
}

$clangBin = Resolve-InputPath $ClangRoot
$msvc = Resolve-InputPath $MsvcRoot
$sdk = Resolve-InputPath $WindowsSdkRoot
$v = $WindowsSdkVersion
$clang = Resolve-InputPath "$clangBin/clang++.exe"
$env:PATH = "$clangBin;$msvc/bin/Hostx64/x64;$env:PATH"
$env:INCLUDE = "$msvc/include;$sdk/Include/$v/ucrt;$sdk/Include/$v/shared;$sdk/Include/$v/um;$sdk/Include/$v/winrt"
$env:LIB = "$msvc/lib/x64;$sdk/Lib/$v/ucrt/x64;$sdk/Lib/$v/um/x64"

if ($Target -in 'qwen', 'inkling', 'd1-r9700') {
    $rocm = Resolve-InputPath $RocmRoot
    $env:ROCM_PATH = $rocm
    $env:PATH = "$rocm/bin;$env:PATH"
}

if ($Target -in 'd1-cpu', 'd1-r9700') {
    $torch = Resolve-InputPath $TorchRoot
    $out = if ($OutputDirectory) { $OutputDirectory } else { Join-Path $PSScriptRoot 'd1/.runtime/native' }
    $d1 = Join-Path $PSScriptRoot 'd1'
    $common = @('-std=c++17', '-O3', '-DNDEBUG', '-D_DLL', '-D_MT', '-Xclang', '--dependent-lib=msvcrt')
    $includes = @("-I$torch/include", "-I$torch/include/torch/csrc/api/include",
        '-Wno-ignored-attributes', '-Wno-deprecated-declarations')
    $baseLibraries = @("$msvc/lib/x64/libomp.lib", "$torch/lib/torch_cpu.lib", "$torch/lib/c10.lib")
    $objects = Join-Path $out $Target
    New-Item -ItemType Directory -Path $objects -Force | Out-Null
    $gemm = Join-Path $objects 'cpu_gemm.obj'
    $engine = Join-Path $objects 'engine.obj'
    Invoke-Checked $clang ($common + @('-mavx2', '-mfma', '-fopenmp', '-c', "$d1/cpu/cpu_gemm.cpp", '-o', $gemm))
    if ($Target -eq 'd1-cpu') {
        Invoke-Checked $clang ($common + $includes + @('-DD1_CPU_ONLY', '-c', "$d1/native/engine.cpp", '-o', $engine))
        Invoke-Checked $clang (@('-shared', $engine, $gemm) + $baseLibraries + @('-o', "$out/d1_cpu_engine.dll"))
        return
    }
    $kernels = Join-Path $objects 'kernels.obj'
    Invoke-Checked $clang ($common + @('-x', 'hip', "--rocm-path=$rocm",
        "--rocm-device-lib-path=$rocm/lib/llvm/amdgcn/bitcode", '--offload-arch=gfx1201', '-ffp-contract=off',
        '-c', "$d1/R9700/kernels.hip", '-o', $kernels))
    Invoke-Checked $clang ($common + $includes + @("-I$rocm/include", '-D__HIP_PLATFORM_AMD__',
        '-c', "$d1/native/engine.cpp", '-o', $engine))
    Invoke-Checked $clang (@('-shared', $engine, $kernels, $gemm) + $baseLibraries +
        @("$torch/lib/torch_hip.lib", "$torch/lib/c10_hip.lib", "$rocm/lib/amdhip64.lib", '-o', "$out/d1_engine.dll"))
    return
}

$build = if ($OutputDirectory) { $OutputDirectory } else { Join-Path $PSScriptRoot "build/$Target" }
$ninjaPath = (Get-Command $Ninja -CommandType Application).Source.Replace('\', '/')
$backend = if ($Target -eq 'host') { 'qwen' } else { $Target }
$flags = @('-S', $PSScriptRoot, '-B', $build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
    "-DCMAKE_MAKE_PROGRAM=$ninjaPath", "-DCMAKE_C_COMPILER=$clangBin/clang.exe",
    "-DCMAKE_CXX_COMPILER=$clang", "-DCMAKE_RC_COMPILER=$sdk/bin/$v/x64/rc.exe", "-DLIGHT_BACKEND=$backend")
if ($Python) { $flags += "-DPython3_EXECUTABLE=$(Resolve-InputPath $Python)" }
if ($Target -eq 'host') { $flags += '-DLIGHT_BUILD_ENGINE=OFF' }
if ($Target -in 'qwen', 'inkling') {
    $flags += @("-DCMAKE_PREFIX_PATH=$rocm", "-DLIGHT_ROCM_ROOT=$rocm")
}
if ($Target -eq 'qwen') {
    $flags += @("-DCMAKE_HIP_COMPILER=$clang", "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$rocm", '-DCMAKE_HIP_FLAGS_RELEASE=')
}
Invoke-Checked $Cmake $flags
Invoke-Checked $Cmake @('--build', $build, '--parallel', $Jobs)

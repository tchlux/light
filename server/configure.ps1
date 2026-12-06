[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$QwenModel,
    [Parameter(Mandatory)][string]$QwenProjector,
    [Parameter(Mandatory)][string]$QwenDraftModel,
    [Parameter(Mandatory)][string]$QwenDraftConfig,
    [Parameter(Mandatory)][string]$QwenRuntime,
    [Parameter(Mandatory)][string]$QwenRuntimeBin,
    [Parameter(Mandatory)][string]$InklingModel,
    [Parameter(Mandatory)][string]$InklingProjector,
    [Parameter(Mandatory)][string]$InklingRuntimeBin,
    [Parameter(Mandatory)][string]$D1ModelDirectory,
    [Parameter(Mandatory)][string]$D1Python,
    [string]$D1RuntimeDirectory,
    [string]$OutputDirectory,
    [string]$BinaryRoot,
    [string]$ListenAddress = '127.0.0.1',
    [int]$LightPort = 8081,
    [int]$LightEnginePort = 8082,
    [int]$D1Port = 8091,
    [int]$D1GpuPort = 8092,
    [int]$D1CpuPort = 8094,
    [int]$Object3DPort = 0,
    [int]$D1Threads = 6,
    [string[]]$GameExecutable = @(),
    [string[]]$GameExclusion = @(),
    [uint32]$GameExitDelayMs
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Resolve-InputPath([string]$Path) {
    (Resolve-Path -LiteralPath $Path).Path
}

function Write-Config([string]$Path, [hashtable]$Config) {
    New-Item -ItemType Directory -Path (Split-Path -Parent $Path) -Force | Out-Null
    $Config | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $Path -Encoding utf8NoBOM
}

function Resolve-GamePaths([string[]]$Paths) {
    foreach ($path in $Paths) {
        if (![IO.Path]::IsPathFullyQualified($path) -or [IO.Path]::GetExtension($path) -ine '.exe') {
            throw "Supply a full path to a game or helper executable: $path"
        }
        [IO.Path]::GetFullPath($path)
    }
}

$gameSettings = @{
    game_executables = @(Resolve-GamePaths $GameExecutable)
    game_exclusions = @(Resolve-GamePaths $GameExclusion)
}

$ports = @($LightPort, $LightEnginePort, $D1Port, $D1GpuPort, $D1CpuPort)
if ($Object3DPort) { $ports += $Object3DPort }
if (($ports | Sort-Object -Unique).Count -ne $ports.Count -or
    @($ports | Where-Object { $_ -lt 1 -or $_ -gt 65535 }).Count) {
    throw 'Configure distinct ports in the range 1 to 65535.'
}

$root = Split-Path -Parent $PSScriptRoot
$out = if ($OutputDirectory) { [IO.Path]::GetFullPath($OutputDirectory) } else { Join-Path $root '.local' }
$build = if ($BinaryRoot) { Resolve-InputPath $BinaryRoot } else { Join-Path $root 'build' }
$python = Resolve-InputPath $D1Python
$modelDir = Resolve-InputPath $D1ModelDirectory
$runtimeDir = if ($D1RuntimeDirectory) { Resolve-InputPath $D1RuntimeDirectory } else { Join-Path $root 'd1/.runtime' }
$d1Worker = Join-Path $root 'd1/server.py'
$policy = Join-Path $out 'memory-policy.json'
$gpuPolicy = Join-Path $out 'gpu-policy.json'
$gameSettings.gpu_policy_file = $gpuPolicy
$light = @{
    host = $ListenAddress
    port = $LightPort
    upstream_port = $LightEnginePort
    engine = Resolve-InputPath "$build/qwen/bin/light_server.exe"
    model = Resolve-InputPath $QwenModel
    projector = Resolve-InputPath $QwenProjector
    runtime = Resolve-InputPath $QwenRuntime
    runtime_bin = Resolve-InputPath $QwenRuntimeBin
    docs_file = Join-Path $root 'docs/SERVER.md'
    docs_directory = Join-Path $root 'docs'
    diagnostics = Resolve-InputPath "$build/server/bin/light_crash_monitor.exe"
    inkling_engine = Resolve-InputPath "$build/inkling/bin/light_inkling_server.exe"
    inkling_model = Resolve-InputPath $InklingModel
    inkling_projector = Resolve-InputPath $InklingProjector
    inkling_runtime_bin = Resolve-InputPath $InklingRuntimeBin
    inkling_request_ceiling_tokens = 1048576
    memory_policy_file = $policy
    memory_peer_port = $D1Port
    decision_api_port = $D1Port
    object3d_gateway_port = $Object3DPort
    shared_context_ceiling_tokens = 46080
    shared_fixed_memory_mib = 23264
    shared_host_working_set_mib = 6144
    shared_host_drain_mib = 12288
    shared_host_abort_mib = 8192
}
$light.engine_arguments = @('-m', $light.model, '--mmproj', $light.projector, '--host', '127.0.0.1',
    '--port', "$LightEnginePort", '--dflash-model', (Resolve-InputPath $QwenDraftModel),
    '--dflash-config', (Resolve-InputPath $QwenDraftConfig), '--dflash-mode', 'auto',
    '--max-context', '200704', '--kv-min-tokens', '2048', '--kv-max-tokens', '200704')

$workerArguments = @('-u', $d1Worker, '--model-dir', $modelDir, '--runtime-dir', $runtimeDir)
$cpu = @{
    service_kind = 'd1'
    service_name = 'Liquid d1-2B CPU decisions'
    cpu_decision_queue = $true
    upstream_port = $D1CpuPort
    engine = $python
    engine_arguments = $workerArguments + @('--port', "$D1CpuPort", '--backend', 'cpu',
        '--cpu-threads', "$D1Threads", '--assist-manager-port', "$D1Port")
    startup_ms = 240000
    stop_grace_ms = 5000
    health_grace_ms = 90000
    child_priority = 'below_normal'
}
$d1 = @{
    host = '127.0.0.1'
    port = $D1Port
    service_kind = 'd1'
    service_name = 'Liquid d1-2B decision service'
    cpu_manager_config = 'cpu/manager.json'
    upstream_port = $D1GpuPort
    engine = $python
    engine_arguments = $workerArguments + @('--port', "$D1GpuPort", '--backend', 'native',
        '--native-weights', 'resident', '--inkling-gap-ms', '15', '--peer-port', "$LightPort")
    model = Resolve-InputPath "$modelDir/model.safetensors"
    docs_file = Join-Path $root 'docs/DECISIONS.md'
    startup_ms = 240000
    stop_grace_ms = 5000
    health_grace_ms = 90000
    manager_priority = 'below_normal'
    child_priority = 'below_normal'
    gpu_host_start_free_mib = 8192
    gpu_host_run_free_mib = 4096
    memory_policy_file = $policy
    memory_peer_port = $LightPort
    object3d_gateway_port = $Object3DPort
    shared_context_ceiling_tokens = 46080
}
if (!(Test-Path -LiteralPath $gpuPolicy) -or $PSBoundParameters.ContainsKey('GameExitDelayMs')) {
    $source = if (Test-Path -LiteralPath $gpuPolicy) { $gpuPolicy } else { Join-Path $PSScriptRoot 'gpu-policy.json' }
    $priority = Get-Content -LiteralPath $source -Raw | ConvertFrom-Json -AsHashtable
    if ($PSBoundParameters.ContainsKey('GameExitDelayMs')) { $priority.game_exit_delay_ms = $GameExitDelayMs }
    Write-Config $gpuPolicy $priority
}
if (!(Test-Path -LiteralPath $policy)) {
    Write-Config $policy @{
        profile = 'shared'; d1_reserve_mib = 7168; headroom_mib = 1024
        min_context_tokens = 2048; max_context_tokens = 200704; revision = 1
    }
}
Write-Config (Join-Path $out 'chat/manager.json') ($light + $gameSettings)
Write-Config (Join-Path $out 'decide/manager.json') ($d1 + $gameSettings)
Write-Config (Join-Path $out 'decide/cpu/manager.json') ($cpu + $gameSettings)

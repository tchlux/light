# Run Light

Create a local configuration after building the manager, workers, and d1 libraries. Supply the model files identified in the [build guide](BUILD.md). Supply the HIP runtime DLL directories for Qwen and Inkling separately.

```powershell
.\server\configure.ps1 -QwenModel $qwen -QwenProjector $qwenProjector `
    -QwenDraftModel $draft -QwenDraftConfig $draftConfig `
    -QwenRuntime $rocm -QwenRuntimeBin $qwenBin `
    -InklingModel $inkling -InklingProjector $inklingProjector -InklingRuntimeBin $inklingBin `
    -D1ModelDirectory $d1Model -D1Python $python
$manager = (Resolve-Path .\build\server\bin\light_manager.exe).Path
Start-Process $manager -ArgumentList '--config', '.local/chat/manager.json' -WindowStyle Hidden
Start-Process $manager -ArgumentList '--config', '.local/decide/manager.json' -WindowStyle Hidden
```

The main Light server listens on `http://127.0.0.1:8081` by default. Use that address for chat, typed decisions, and optional vision. The decision service and model workers bind to loopback. `-ListenAddress` changes only the client-facing listener. Use it on a trusted network. Set `-Object3DPort 8093` when starting the optional vision gateway on the same host.

See the [vision gateway guide](VISION.md) to enable SAM 2 segmentation, SAM 3D reconstruction, and automatic GPU handoff.

Each new model starts on demand. Send the intended POST request and retry a retryable `503` after the indicated `Retry-After` interval. Status, readiness, and metrics polls do not start a model. Both managers serve `GET /docs`.

| Route | Purpose |
| --- | --- |
| `GET /manager/status` | Selected model, worker state, generation, errors, and pending work |
| `GET /health` | Readiness and fitted worker limits |
| `GET /health/decide`, `/health/vision` | Readiness of the private decision service and optional vision gateway |
| `GET /manager/status/decide`, `/manager/status/vision` | Decision and vision worker state through the main server |
| `GET /docs`, `/docs/ARCHITECTURE.md`, `/docs/API.md`, `/docs/DECISIONS.md`, `/docs/VISION.md` | Server and endpoint documentation |
| `POST /v1/chat/completions`, `/v1/generate`, `/v1/score` | Text and multimodal inference |
| `POST /v1/decide`, `/v1/objects` | Typed decisions and 3D job submission |
| `GET /v1/objects/{id}` | 3D job state and artifact links |
| `POST /internal/sam2/segment` | Local segmentation of files under the configured job directory |
| `GET /metrics` | Latest counters and their sample generation, age, and freshness |
| `GET /manager/memory` | Requested and applied memory policy |
| `POST /manager/pause`, `/manager/resume`, `/manager/retry` | Local chat supervisor controls |
| `POST /shutdown` | Stop the manager and its worker |

Use live rates only while `engine_snapshot_stale` is false. To compute generation throughput over an interval, read the change in `generated_tokens` and divide by the corresponding shared elapsed time. Use two snapshots from the same engine generation. Decode step rates exclude idle, queueing, and prefill time.

The shared profile reserves adapter memory for d1 assistance. The completions profile keeps d1 on CPU. A persistent memory shortage closes admissions, drains work, and releases the affected worker. Read manager status before asking a client to retry.

## GPU priority

1. **Games.** A detected game blocks new inference from running. The managers stop their inference workers. The vision gateway cancels active work and releases the GPU by default. The game exit delay applies to all three services.
2. **Vision.** The gateway schedules admitted segmentation and reconstruction jobs in arrival order. It reserves a turn, which closes new text GPU admissions and lets accepted GPU work finish, including asynchronous jobs. When completions are waiting, vision releases the GPU after the active vision jobs finish. A SAM 3D worker can stay warm while there is no waiting text demand. d1 can continue on CPU during a vision turn.
3. **Completions and decisions.** The GPU serves text and eligible d1 overflow under the active memory profile. Workers load on demand. d1 starts on CPU, and the queued CPU work must exceed the configured threshold before it can request GPU assistance. d1 releases its GPU worker when overflow clears.

Setup copies [`server/gpu-policy.json`](../server/gpu-policy.json) to `.local/gpu-policy.json`. Both managers use that file, including d1's CPU worker settings. Edit one file and restart both managers to apply changes. The gateway checks that the two managers report the same policy and applies it on its next turn.

| Setting | Default | Effect |
| --- | --- | --- |
| `game_exit_delay_ms` | 60,000 | Wait after the last detected game closes |
| `vision_on_game` | `cancel` | Stop active vision jobs for a game. Set `finish_active` to let active jobs finish |
| `vision_idle_ms` | 600,000 | Keep SAM 3D warm with no waiting text request |
| `handoff_timeout_ms` | 600,000 | Limit how long either service waits to take a GPU turn |
| `text_drain_quiet_ms` | 2,000 | Require this quiet interval after accepted GPU work clears |
| `chat_idle_ms` | 28,800,000 | Unload Qwen or Inkling after eight hours of inactivity |
| `decision_idle_ms` | 300,000 | Unload idle d1 workers after five minutes |
| `decision_gpu_queue_ms` | 5,000 | Estimated waiting CPU work above which d1 can request GPU assistance |

Check `GET /manager/status` for the effective `gpu_policy`, `game_priority_active`, and GPU handoff state. The vision gateway also reports the policy agreement between its peers.

## Game detection

On Windows, the managers check running processes about once per second. They find Steam libraries through the Windows registry and Steam's local library and install manifests. A running executable in a discovered game directory triggers the game policy. The Steam client, overlays, and common helper processes are filtered out.

For games installed through other launchers or outside a discovered Steam library, add `-GameExecutable 'D:\Games\Example\Game.exe'` to the configure command. Use the full path to the game executable. For persistent helpers that trigger detection, add their full paths with `-GameExclusion 'D:\Games\Example\Helper.exe'`. Both options accept arrays of paths. The setup command writes the same lists to all three manager configs. Restart the managers after editing the generated lists.

When a game starts, the managers cancel in-flight inference and stop loaded workers. This frees the VRAM used by Qwen, Inkling, and d1 GPU assistance. The d1 CPU worker also stops to free host resources. `-GameExitDelayMs` sets the shared policy's cooldown during setup.

Open `GET /manager/status` while the game is running. Confirm that `games` lists the title or configured executable, `state` is `gaming_blocked`, and `engine_pid` is `0` after the worker exits. On the d1 manager, `cpu` also reports the CPU worker state. After closing the game, watch for `unloaded` once the cooldown ends. If a game is absent from `games`, check that the manager's Windows account can read the Steam library and query the running game executable. See the [vision gateway policy](VISION.md#game-detection) for SAM 2 and SAM 3D.

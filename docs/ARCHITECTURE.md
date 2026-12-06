# Architecture

The Windows Light manager is the client-facing HTTP server. It selects the chat model, forwards decision and vision requests to private loopback services, and serves operational status and documentation. Each model worker loads its own assets and owns its model state.

```text
Light server
  ├── Chat supervisor → Qwen or Inkling worker
  ├── Decision service → d1 CPU worker and optional R9700 worker
  └── Vision gateway → SAM 2 worker and SAM 3D worker
```

| Component | Source | Interface |
| --- | --- | --- |
| HTTP routing, admission, worker lifecycle, telemetry | `server/` | [Server status and controls](SERVER.md) |
| Qwen native inference, image projector, speculative decode | `qwen/R9700/` | [Chat and raw generation](API.md) |
| Inkling inference, scoring, shared KV arena | `inkling/R9700/` | [Chat and scoring](API.md) |
| d1 typed decision runtime, CPU matrix kernels, HIP kernels | `d1/`, `d1/cpu/`, `d1/R9700/` | [Typed decisions](DECISIONS.md) |
| SAM 2 segmentation and mask output | `sam2/R9700/` | [Segmentation request](VISION.md#segment-images) |
| SAM 3D reconstruction, sparse HIP operators, pose export | `sam3d/R9700/` | [Reconstruction and artifacts](VISION.md) |

## GPU ownership

The chat and decision supervisors coordinate GPU residency with the vision gateway. A vision reservation stops new text GPU admissions and lets accepted work drain. d1 can continue on CPU during a vision turn. A detected game takes priority over inference. The [GPU policy](SERVER.md#gpu-priority) defines cooldown, drain, and idle times. The active [memory profile](SERVER.md) sets the GPU allocation available to each inference service.

## Worker lifetime

Chat and d1 load on demand. A cold request can receive a retryable `503`. Read its guidance and `Retry-After` before resubmitting. Vision reconstruction returns a job ID. Poll that job for completion and fetch its artifacts from the same server. Segmentation runs synchronously and reads files under the configured job directory on the server host.

Use each service's health and status routes to distinguish a cold worker, queued handoff, game cooldown, and startup failure. Sample throughput over shared wall time and use metrics from one worker generation per wave. [Measurement procedure](PERFORMANCE.md)

Keep checkpoints and runtime assets in external directories. [Build and asset setup](BUILD.md)

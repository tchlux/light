# Light

Light serves text generation, typed decisions, image segmentation, and 3D object reconstruction through one client-facing HTTP server on Windows. It loads model workers on demand and coordinates access to the Radeon AI PRO R9700.

| Directory | Contents |
| --- | --- |
| `server/` | HTTP, model routing, process supervision, telemetry, and tools |
| `qwen/R9700/` | Qwen text and vision, native HIP kernels, and DFlash 2 |
| `inkling/R9700/` | Inkling text and vision, HIP compute, and a shared KV arena |
| `d1/cpu/` | d1 CPU matrix kernels for Windows x64 with AVX2 and FMA |
| `d1/R9700/` | d1 HIP kernels. Both d1 workers use the shared runtime under `d1/`. |
| `sam2/R9700/` | SAM 2.1 Hiera Large image segmentation |
| `sam3d/R9700/` | SAM 3D Objects reconstruction, ROCm operators, and pose export |

[Build and download models](docs/BUILD.md) · [Run Light](docs/SERVER.md) · [Architecture](docs/ARCHITECTURE.md) · [Chat API](docs/API.md) · [Decision API](docs/DECISIONS.md) · [Vision setup and API](docs/VISION.md) · [Performance](docs/PERFORMANCE.md)

The server owns client-facing routing and coordinates admission, worker lifecycle, and GPU turns. Private services and model workers bind to loopback. Model workers own their weights and compute state. The server reports worker state and marks stale metrics.

Qwen keeps model execution, sampling, and recurrent state in its native engine. DFlash proposes tokens that the target verifies. The vision projector and the extracted matrix kernels use the bundled llama.cpp components.

Inkling uses a preallocated GPU arena for full-history and sliding-window state. The scheduler can use the same arena for a wide batch of short requests when the fitted capacity permits it. d1 uses the pinned Liquid readout and calibration for both devices. Its CPU queue estimates waiting work and requests R9700 assistance when that estimate exceeds five seconds.

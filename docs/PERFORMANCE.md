# Performance

## Build and runtime

| Component | Version |
| --- | --- |
| Host | Windows 10 x64 22H2, build 19045.6456 |
| CPU | AMD Ryzen 5 5600, six d1 CPU threads |
| Host memory | 32 GiB |
| GPU | AMD Radeon AI PRO R9700, `gfx1201`, driver 32.0.31036.15 |
| CMake and Ninja | 4.4.2 and 1.13.0.git.kitware.jobserver-pipe-1 |
| AMD Clang | 23.0.0git, ROCm SDK build b10569 |
| MSVC and Windows SDK | 14.44.35207 and 10.0.26100.0 |
| Qwen HIP runtime | ROCm 7.14.0, build b10569, HIP DLL 10.0.3581.0 |
| Inkling HIP runtime | build b12568, HIP DLL 10.0.3688.0 |
| d1 runtime | Python 3.12.14, PyTorch 2.9.1+rocm7.2.1, Transformers 5.19.0 |

See the [asset digests](BUILD.md#model-files) and [compute source revisions](../THIRD_PARTY_NOTICES.md) for the model and engine inputs.

## Measured throughput

| Chat workload | Concurrent clients | Completion cap | Waves | Completion tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Qwen ordinary | 8 | 128 | 3 | 151.70 |
| Qwen DFlash 2 | 3 | 512 | 5 | 338.26 |
| Inkling ordinary | 8 | 128 | 3 | 197.37 |
| Inkling short-request burst | 384 | 72 | 2 | 872.51 |

The short-request burst used the completions profile and fitted 384 short-request slots. The ordinary chat and DFlash waves used the shared profile.

| d1 four-question invoice burst | CPU requests | GPU requests | Requests/s | Answers/s |
| --- | ---: | ---: | ---: | ---: |
| CPU only | 24 | 0 | 0.382 | 1.529 |
| CPU with R9700 assistance | 10 | 14 | 0.858 | 3.432 |

With both workers warm in the shared profile, eight Inkling clients and one CPU decision producer completed 121.41 output tokens/s and 0.79 decisions/s over two waves. The Inkling worker kept the same 45,056-row KV pool through both waves.

## Reproduce the measurements

Run the chat waves on an idle R9700 after build tasks finish. Match model files, memory policy, and reasoning settings across repeats. Set Qwen DFlash mode to `off` for the ordinary wave and `on` for the DFlash wave. Select the completions profile for the Inkling burst. The worker must report at least 384 fitted short-request slots in `/health`.

```powershell
& $python server/tools/benchmark_chat.py qwen-ordinary --output .local/qwen-ordinary.json
& $python server/tools/benchmark_chat.py qwen-dflash --rounds 5 --output .local/qwen-dflash.json
& $python server/tools/benchmark_chat.py inkling-ordinary --output .local/inkling-ordinary.json
& $python server/tools/benchmark_chat.py inkling-burst --rounds 2 --output .local/inkling-burst.json
& $python d1/benchmark_cpu.py cpu-burst --output .local/d1-cpu.json
& $python d1/benchmark_cpu.py burst --output .local/d1-burst.json
& $python d1/benchmark_shared.py --resident --tokens 48 --rounds 2 --output .local/shared.json
```

Select the completions memory profile for `cpu-burst` and shared for `burst` and co-serving. A d1 burst starts with the CPU worker warm and the GPU helper unloaded. The timer includes helper startup. Warm both workers before the resident co-serving test. It starts eight chat clients with one CPU decision producer and counts both until the last response. A decision request can answer several named questions.

For chat, divide all completion tokens, including reasoning, by the sum of the wave durations. Each wave starts at the client barrier and ends on the last completion. It includes queueing, prefill and streaming. It excludes worker startup and warmup. Each wave uses one worker generation.

## Vision

One parallel gateway run on the R9700 completed a four-frame batch and one image-plus-mask reconstruction in 201.02 shared seconds, including worker startup and artifact download. [Vision setup and requests](VISION.md)

| Worker | Workload | Model load | Inference | Output |
| --- | --- | ---: | ---: | --- |
| SAM 2.1 Hiera Large | Four 6,720 × 4,480 frames | 6.95 s | 24.02 s across four frames | 13 masks per frame |
| SAM 3D Objects | One image and foreground mask, with MoGe depth | 115.78 s | 68.83 s | 869,376 Gaussian splats and one pose |

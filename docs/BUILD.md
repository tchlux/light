# Build Light

Use PowerShell 7 on Windows x64. Install CMake, Ninja, an x64 MSVC toolset, the Windows SDK, and Clang. Set `$msvc` to the versioned MSVC directory containing `include`, `lib`, and `bin`. Set `$python` to the Python 3.12 interpreter. For an R9700 build, set `$rocm` to the Windows ROCm SDK root containing headers, libraries, device bitcode, and `bin`. The target is `gfx1201`. See [measured toolchain versions](PERFORMANCE.md#build-and-runtime). [AMD ROCm SDK installation](https://rocm.docs.amd.com/en/docs-7.14.0/install/rocm.html)

```powershell
$clang = Join-Path $rocm 'lib/llvm/bin'
$tools = @{ ClangRoot = $clang; MsvcRoot = $msvc; Python = $python }
.\build.ps1 -Target server @tools
.\build.ps1 -Target host @tools
.\build.ps1 -Target qwen -RocmRoot $rocm @tools
.\build.ps1 -Target inkling -RocmRoot $rocm @tools
ctest --test-dir build/server --output-on-failure
ctest --test-dir build/host --output-on-failure
ctest --test-dir build/qwen --output-on-failure
```

The `server` target builds the manager and crash monitor. The `host` target also builds the Qwen host tests. The `qwen` and `inkling` targets use independent CMake build trees so each engine can select its own ggml and HIP graph settings. C++ executables are written to `build/<target>/bin/`. Pass `-Cmake`, `-Ninja`, or `-OutputDirectory` to select tools or an output path explicitly.

## d1 native libraries

Use a Python 3.12 x64 environment. Install the matching PyTorch build and the packages in `d1/requirements.txt`. The [qualified versions](PERFORMANCE.md) include the PyTorch ABI. Build each d1 library against the same PyTorch package that will load it. Use the ROCm PyTorch package for the R9700 worker. Complete [Model files](#model-files) before packing d1.

```powershell
$torch = & $python -c "from pathlib import Path; import torch; print(Path(torch.__file__).parent)"
.\build.ps1 -Target d1-cpu -TorchRoot $torch @tools
.\build.ps1 -Target d1-r9700 -TorchRoot $torch -RocmRoot $rocm @tools
& $python d1/native/pack.py --model-dir $d1Model --cpu
& $python d1/native/pack.py --model-dir $d1Model
& $python d1/tests/test_decision_queue.py
```

The fetcher verifies the files of the pinned Liquid release. Packing writes the CPU and R9700 shards under `d1/.runtime/native/`, next to the compiled libraries. For an external runtime directory, pass its `native` subdirectory to `build.ps1 -OutputDirectory` and select its `cpu-weights` and `weights` subdirectories with the packer's `--output` option.

## Model files

Use these assets with the qualified hardware and runtime. The model licenses apply to the assets. The SHA-256 digest identifies each exact file.

Install the Hugging Face CLI (`hf`). From the Light checkout, download the pinned chat assets to an external model directory. Use these variables with [server setup](SERVER.md). The vision guide lists its own [model weights and runtime](VISION.md#get-the-model-weights).

```powershell
$models = Join-Path (Split-Path -Parent (Get-Location).Path) 'light-models'
$qwenDir = Join-Path $models 'qwen'
$inklingDir = Join-Path $models 'inkling'
$draftDir = Join-Path $models 'qwen-dflash'
$d1Model = Join-Path $models 'd1'

hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_XL.gguf mmproj-F16.gguf `
    --revision 7c7d2b1d6181ee8bfd1ba86fe8ae9211f8b72637 --local-dir $qwenDir
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf mmproj-F16.gguf `
    --revision b2e415de8b29881139b0cd0082d1b710827aba96 --local-dir $inklingDir
hf download Lucebox/Qwen3.8-27B-DFlash2-GGUF Qwen3.8-27B-DFlash2-Q8_0.gguf `
    --revision 75e1313ad218ab9fe94cfaeb67c1c4ccdf9e06fe --local-dir $draftDir
hf download incoai/Qwen3.8-27B-DFlash2 config.json `
    --revision 015e795645c74b1a0eeef3b570031fb62e769bc5 --local-dir $draftDir
& $python d1/fetch_model.py --model-dir $d1Model

$qwen = Join-Path $qwenDir 'Qwen3.8-27B-UD-Q4_K_XL.gguf'
$qwenProjector = Join-Path $qwenDir 'mmproj-F16.gguf'
$draft = Join-Path $draftDir 'Qwen3.8-27B-DFlash2-Q8_0.gguf'
$draftConfig = Join-Path $draftDir 'config.json'
$inkling = Join-Path $inklingDir 'Inkling-2-Mini-UD-Q4_K_XL.gguf'
$inklingProjector = Join-Path $inklingDir 'mmproj-F16.gguf'
```

Use `Get-FileHash -Algorithm SHA256` to check each download. Set `$qwenBin` to the Qwen HIP DLL directory. For the measured Inkling runtime, extract the R9700 Windows package from the Unsloth release and set `$inklingBin` to the directory containing its HIP DLLs. `-QwenRuntime` takes the Qwen SDK root. [Inkling runtime release](https://github.com/unslothai/llama.cpp/releases/tag/b12568-mix-8eebad4)

| Asset | SHA-256 |
| --- | --- |
| Qwen3.8-27B-UD-Q4_K_XL.gguf | `3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e` |
| Qwen mmproj-F16.gguf | `cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e` |
| Qwen3.8-27B-DFlash2-Q8_0.gguf | `bb727abc583498aa4deea8b3cd0c34c2d96553954cbff25b5f7bdd469f0f1306` |
| Qwen DFlash 2 config.json | `873e3556509b0da06e29654ba00d4944888d4b5e8a33afde25f7eb27d321e980` |
| Inkling-2-Mini-UD-Q4_K_XL.gguf | `e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15` |
| Inkling mmproj-F16.gguf | `3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f` |
| d1-2B model.safetensors | `b5e573687315e82ea80f4f7dd8d76b5cec3b6ee97e3509fd0493cfebb203719f` |

The Qwen server also accepts an optional external `luce_q4k_m512_gfx1201.hsaco` for the Q4_K projection selected by `LIGHT_Q4_MMQ=1`. Set `LIGHT_Q4_MMQ_HSACO` to its full path. The qualified configuration uses the compiled kernels. The external artifact's SHA-256 is `0105c6f980eee03d3d45334e2c3b9f2bcf5f0780c209da61f3db4abdc0311448`.

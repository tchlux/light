# Image segmentation and 3D reconstruction

Light runs SAM 2.1 Hiera Large and SAM 3D Objects on the Radeon AI PRO R9700. The vision gateway coordinates access to the adapter with the chat and decision managers. Clients use the main Light server. Both vision workers use Windows x64, Python 3.12, PyTorch 2.9.1+rocm7.2.1, and torchvision 0.24.1+rocm7.2.1. [AMD installation guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/install/installrad/windows/install-pytorch.html)

## Prepare the source and environment

Install PowerShell 7, Git, uv, and the Hugging Face CLI (`hf`). Create a Python 3.12 environment and install the AMD ROCm wheels with the AMD guide above. Set `$python` to that environment's `python.exe`. Run the commands below from the Light checkout. The examples use sibling directories for upstream source and model assets.

```powershell
$parent = Split-Path -Parent (Get-Location).Path
$external = Join-Path $parent 'light-dependencies'
$models = Join-Path $parent 'light-models'
$segmentationRoot = Join-Path $parent 'vision-jobs'
New-Item -ItemType Directory -Force $external, $models, $segmentationRoot | Out-Null
$sam2 = Join-Path $external 'sam2'
$sam3d = Join-Path $external 'sam-3d-objects'
$native = Join-Path $external 'sam3d-rocm'

git clone https://github.com/facebookresearch/sam2.git $sam2
git -C $sam2 checkout --detach 2b90b9f5ceec907a1c18123530e92e794ad901a4
git clone https://github.com/facebookresearch/sam-3d-objects.git $sam3d
git -C $sam3d checkout --detach f91db411c50efee93d8db7aeb323885650f6f722
.\sam3d\R9700\prepare.ps1 -Python $python -Source $sam3d -OutputDirectory $native
```

The preparation command installs the vision dependencies and makes a separate SAM 3D source tree with Windows ROCm sparse convolution and attention. [SAM 2 source](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) · [SAM 3D source](https://github.com/facebookresearch/sam-3d-objects/tree/f91db411c50efee93d8db7aeb323885650f6f722)

For SAM 2 segmentation alone, the AMD wheels and `opencv-python==5.1.0.95`, `numpy==2.5.5`, `pillow==12.3.0`, `hydra-core==1.3.2`, and `iopath==0.1.10` suffice. The worker loads SAM 2 from its source checkout and uses OpenCV for connected components.

## Get the model weights

Use any external directory for `--models-dir`. Keep these paths relative to it.

| Path | Model |
| --- | --- |
| `sam2/sam2.1_hiera_large.pt` | SAM 2.1 Hiera Large |
| `sam3d-objects/checkpoints/pipeline.yaml` and its sibling checkpoint files | SAM 3D Objects |
| `sam3d-objects/moge-vitl/model.pt` | MoGe depth |
| `torch-cache/hub/` | DINOv2 source and encoder weights |

Download SAM 2 from Meta. For SAM 3D Objects, request access on the model page and sign in with an approved Hugging Face account. The DINOv2 command downloads the encoder into the external Torch Hub cache. [SAM 2 checkpoint](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) · [SAM 3D access](https://huggingface.co/facebook/sam-3d-objects) · [MoGe weights](https://huggingface.co/Ruicheng/moge-vitl) · [DINOv2 source](https://github.com/facebookresearch/dinov2)

```powershell
New-Item -ItemType Directory -Force "$models/sam2" | Out-Null
curl.exe -fL 'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt' -o "$models/sam2/sam2.1_hiera_large.pt"
hf auth login
hf download facebook/sam-3d-objects --revision 2e73555018d2741ccd486e56c24fac41155a1dc6 --include 'checkpoints/*' --local-dir "$models/sam3d-objects" --max-workers 1
hf download Ruicheng/moge-vitl model.pt --revision ad326bfb61facd6c52b5a825bc1e34d7c97d9672 --local-dir "$models/sam3d-objects/moge-vitl"
$env:TORCH_HOME = Join-Path $models 'torch-cache'
& $python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14_reg', trust_repo=True)"
```

| Checkpoint | SHA-256 |
| --- | --- |
| SAM 2.1 Hiera Large | `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` |
| MoGe ViT-L | `da96b09a0485a3c45a5aa455e67743c8b4efc4dd8437c1f2aa93c2b4303d957f` |
| DINOv2 ViT-L/14 with registers | `36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51` |

## Run the gateway

Generate the chat and decision configurations with `server/configure.ps1 -Object3DPort 8093` and start both managers as described in the [server guide](SERVER.md). They must use the same memory policy. The gateway listens on loopback by default.

```powershell
& $python -m server.vision.object3d_http_server --native --parallel-vision --port 8093 --models-dir $models --sam3d-source $native --sam2-source $sam2 --segmentation-root $segmentationRoot
```

Use `--light-port` and `--d1-port` when the managers listen on custom ports. Use `--torch-home` for a different DINOv2 cache and `--runtime-dir` for worker logs and writable MIOpen caches. To run only segmentation, omit `--sam3d-source` and supply the SAM 2 source, checkpoint, and segmentation root. To run only reconstruction, omit `--sam2-source` and `--segmentation-root`. In parallel mode one segmentation batch can overlap one reconstruction. The scheduler drains the text GPU workers before taking the GPU. d1 CPU work can continue.

### Game detection

The gateway uses the [shared GPU priority policy](SERVER.md#gpu-priority). Games and the exit cooldown block new GPU work. The default policy cancels active vision jobs and releases the GPU. Cancelled reconstruction jobs report `gaming_active` in the job status. Cancelled segmentation requests return HTTP 503 with the same code. Choose `finish_active` in the policy to let active jobs finish. When the cooldown ends, queued jobs can take a new turn.

### Segment images

Send a local JSON POST to `/internal/sam2/segment` with one to eight absolute PNG or JPEG paths in `frames` and a new absolute `output_dir`. All paths must resolve inside the configured segmentation root, and the output parent must exist. For a single image, an optional `point: [x, y]` supplies a foreground point in stored image coordinates.

```powershell
$body = @{ frames = @("$segmentationRoot/image.png"); output_dir = "$segmentationRoot/masks" }
Invoke-RestMethod 'http://127.0.0.1:8081/internal/sam2/segment' -Method Post -ContentType 'application/json' -Body ($body | ConvertTo-Json) -TimeoutSec 1260
```

The response lists frames in input order, with dimensions, inference seconds, and up to 16 masks per frame. Each mask includes a PNG path, area in pixels, and a bounding box as `[x, y, width, height]`. Mask values are 0 for background and 255 for foreground.

### Reconstruct one object

Send an RGB PNG or JPEG and a same-size foreground mask as a multipart POST to `/v1/objects`. The mask must be PNG and may use values 1 or 255 for foreground.

```powershell
$base = 'http://127.0.0.1:8081'
$job = curl.exe -fsS -F "image=@$segmentationRoot/image.png" -F "mask=@$segmentationRoot/masks/frame-00/mask-00.png" "$base/v1/objects" | ConvertFrom-Json
curl.exe -fsS "$base$($job.status_url)"
```

Poll `status_url` until the job succeeds or fails. On success, fetch the returned `object.ply` and `transform.json` artifact paths. The PLY contains Gaussian splats in object-local coordinates. Multiply a homogeneous column vector by the row-major `object_to_camera` matrix to place it into OpenCV camera coordinates. X points right, Y down, and Z forward.

For metric placement, add a `pointmap` multipart field with three little-endian float32 values per image pixel in row-major order. Coordinates use meters and must align to the stored image. Supply finite foreground points with positive Z, or three NaNs for missing depth. A job without a pointmap uses MoGe depth and returns model-estimated scale.

## Check the gateway and operators

Run these tests from the Light checkout after building the shared manager. The fixtures exercise the HTTP and pose contracts, transfer the GPU turn between isolated managers, and compare the native operators with PyTorch references.

```powershell
$env:LIGHT_TEST_MANAGER = (Resolve-Path build/server/bin/light_manager.exe).Path
& $python -m unittest server.vision.tests.test_object3d server.vision.tests.test_handoff sam3d.R9700.tests.test_native_ops
```

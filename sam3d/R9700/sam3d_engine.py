"""Input validation and inference using Meta's pinned SAM 3D notebook API."""

from io import BytesIO
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from PIL import Image, UnidentifiedImageError


MAX_PIXELS = 32_000_000
CAMERA_AXES = (-1, -1, 1)  # OpenCV <-> upstream PyTorch3D camera coordinates


def read_image(data, formats):
    try:
        with Image.open(BytesIO(data), formats=formats) as image:
            if (min(image.size) < 2 or image.width * image.height > MAX_PIXELS
                    or getattr(image, "n_frames", 1) > 1):
                raise ValueError("Use a single image at least 2 × 2 and at most 32 megapixels.")
            image.load()
            return image.copy()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("Use a readable PNG or JPEG image and a PNG mask.") from exc


def read_input(fields):
    image = read_image(fields["image"], ("PNG", "JPEG"))
    if image.mode != "RGB":
        image = image.convert("RGB")
    mask = read_image(fields["mask"], ("PNG",))
    if image.size != mask.size:
        raise ValueError("The image and mask must have the same dimensions.")
    if "transparency" in mask.info or "A" in mask.getbands():
        alpha = mask.convert("RGBA").getchannel("A")
        if alpha.getextrema() != (255, 255):
            mask = alpha
    values = np.asarray(mask.convert("L"))
    foreground = values != 0
    if (not foreground.any() or
            not ((values == 0) | (values == 1) | (values == 255)).all()):
        raise ValueError("The mask must contain foreground and use only 0, 1 or 255.")

    points = None
    if "pointmap" in fields:
        raw = fields["pointmap"]
        if len(raw) != 12 * values.size:
            raise ValueError("The pointmap must contain H × W × 3 little-endian float32 values.")
        points = np.frombuffer(raw, dtype="<f4").reshape(*values.shape, 3)
        valid = np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
        if not (valid | np.isnan(points).all(axis=-1)).all():
            raise ValueError("Use finite XYZ with Z > 0 or three NaNs for missing depth.")
        if np.count_nonzero(valid & foreground) < 3:
            raise ValueError("Supply at least three valid foreground depth samples.")
        points = points * np.asarray(CAMERA_AXES, dtype=np.float32)
    return np.asarray(image), foreground, points


def export_transform(native_matrix, has_pointmap):
    # Transform3d stores row-vector matrices. The output contract uses column vectors
    # in OpenCV camera space. Leave the raw PLY in its native local frame.
    native_matrix = np.asarray(native_matrix, dtype=np.float64)
    if (native_matrix.shape != (4, 4) or not np.isfinite(native_matrix).all()
            or not np.allclose(native_matrix[:, 3], [0, 0, 0, 1])):
        raise ValueError("SAM 3D returned an invalid pose.")
    matrix = np.diag((*CAMERA_AXES, 1)) @ native_matrix.T
    if np.linalg.det(matrix[:3, :3]) <= 0:
        raise ValueError("SAM 3D returned a nonpositive pose scale.")
    return {
        "schema_version": 1,
        "object_to_camera": matrix.tolist(),
        "matrix_order": "row_major",
        "vector_convention": "column",
        "source_frame": "sam3d_gaussian_ply_local",
        "target_frame": "opencv_camera",
        "camera_axes": {"x": "right", "y": "down", "z": "forward"},
        "camera_units": "meters" if has_pointmap else "model_estimated",
        "depth_source": "lidar_pointmap" if has_pointmap else "moge",
    }


class Sam3dEngine:
    def __init__(self, source: Path, config: Path):
        windows = platform.system() == "Windows"
        if not (windows or platform.system() == "Linux") or platform.machine().lower() not in ("x86_64", "amd64"):
            raise RuntimeError("Run the SAM 3D worker on a Windows or Linux x86-64 GPU host.")
        if not config.is_file():
            raise RuntimeError("Download the gated SAM 3D checkpoints before starting the worker.")

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot see the worker GPU.")
        if windows and not torch.version.hip:
            raise RuntimeError("Install AMD ROCm PyTorch for the native Windows worker.")
        gpu = torch.cuda.get_device_properties(0)
        if not torch.version.hip and (not torch.version.cuda or gpu.total_memory < 32_000_000_000):
            raise RuntimeError("Use Meta's NVIDIA setup with at least 32 GB, or the AMD Ryzers port.")
        self.torch = torch
        self.gpu = {"name": gpu.name, "total_vram_bytes": gpu.total_memory,
                    "runtime": "rocm" if torch.version.hip else "cuda"}
        self.config = config
        if windows:
            from .native_inference import inference_factory
            self.inference_factory = inference_factory(source)
        else:
            if not (source / "notebook" / "inference.py").is_file():
                raise RuntimeError("The SAM 3D source checkout is missing.")
            sys.path.insert(0, str(source / "notebook"))
            from inference import Inference
            self.inference_factory = Inference
        self.inference = None

    def run(self, inputs, folder):
        from plyfile import PlyData
        from pytorch3d.transforms import quaternion_to_matrix
        from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform

        torch = self.torch
        cold = self.inference is None
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats(0)
        if cold:
            inference = self.inference_factory(str(self.config), compile=False)
            torch.cuda.synchronize(0)
            self.inference = inference
        load_ms = (time.monotonic() - started) * 1000 if cold else 0

        image, mask, points = inputs
        pointmap = torch.from_numpy(points) if points is not None else None
        infer_started = time.monotonic()
        # Keep Meta's demo options, and decode only the requested artifact.
        with torch.no_grad():
            output = self.inference._pipeline.run(
                self.inference.merge_mask_to_rgba(image, mask), None, 42,
                stage1_only=False, with_mesh_postprocess=False, with_texture_baking=False,
                with_layout_postprocess=False, use_vertex_color=True,
                pointmap=pointmap, decode_formats=["gaussian"],
            )
            native = compose_transform(
                scale=output["scale"],
                rotation=quaternion_to_matrix(output["rotation"]),
                translation=output["translation"],
            ).get_matrix()[0].detach().double().cpu().numpy()
        torch.cuda.synchronize(0)
        infer_ms = (time.monotonic() - infer_started) * 1000
        pose = export_transform(native, points is not None)
        ply = folder / "object.ply"
        output["gs"].save_ply(str(ply))
        vertices = PlyData.read(str(ply))["vertex"]
        if not vertices.count or any(
            not (np.isfinite(vertices[key]) if key != "opacity" else
                 ~np.isnan(vertices[key])).all() for key in vertices.data.dtype.names
        ):
            raise ValueError("SAM 3D returned an empty or invalid Gaussian PLY.")
        (folder / "transform.json").write_text(json.dumps(pose, indent=2) + "\n", encoding="utf-8")
        return {
            "model_load_ms": round(load_ms, 1),
            "inference_ms": round(infer_ms, 1),
            "gaussian_count": vertices.count,
            "gpu": {**self.gpu, "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)},
        }

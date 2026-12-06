"""Run SAM 2.1 automatic image segmentation in a short-lived GPU worker."""

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch

CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
MAX_MASKS = 16


def connected_components(mask):
    """Supply SAM 2's 8-connected label and area tensors on Windows."""
    masks = mask.to(device="cpu", dtype=torch.uint8).numpy()
    labels = np.empty_like(masks, dtype=np.int32)
    areas = np.empty_like(labels)
    for index, plane in enumerate(masks[:, 0]):
        _, label, stats, _ = cv2.connectedComponentsWithStats(plane, connectivity=8)
        counts = stats[:, cv2.CC_STAT_AREA].copy()
        counts[0] = 0
        labels[index, 0] = label
        areas[index, 0] = counts[label]
    return (torch.from_numpy(labels).to(mask.device), torch.from_numpy(areas).to(mask.device))


def make_generator(source, checkpoint):
    sys.path.insert(0, str(source))
    from sam2 import automatic_mask_generator
    from sam2.build_sam import build_sam2
    from sam2.utils import misc

    misc.get_connected_components = connected_components
    if not torch._C._dispatch_has_kernel_for_dispatch_key("torchvision::nms", "CUDA"):
        cpu_nms = automatic_mask_generator.batched_nms

        def batched_nms(boxes, scores, categories, threshold):
            return cpu_nms(boxes.cpu(), scores.cpu(), categories.cpu(), threshold).to(boxes.device)

        automatic_mask_generator.batched_nms = batched_nms
    model = build_sam2(CONFIG, str(checkpoint), device="cuda")
    return automatic_mask_generator.SAM2AutomaticMaskGenerator(
        model, points_per_side=8, pred_iou_thresh=0.86, stability_score_thresh=0.90,
        min_mask_region_area=100, output_mode="uncompressed_rle",
    )


@torch.inference_mode()
def segment(frames, output, source, checkpoint, point=None):
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("SAM 2 requires an AMD ROCm GPU.")
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    generator = make_generator(source, checkpoint)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.utils.amg import mask_to_rle_pytorch, rle_to_mask

    report = []
    for index, path in enumerate(frames):
        with Image.open(path) as image:
            rgb = np.array(image.convert("RGB"))
        started = time.perf_counter()
        if point is None:
            # SAM materializes full-resolution logits for three predictions per
            # point. Bound the intermediate size without changing the point grid.
            generator.points_per_batch = max(1, min(64, 12_000_000 // (rgb.shape[0] * rgb.shape[1])))
            candidates = generator.generate(rgb)
        else:
            x, y = np.clip(point, 0, [rgb.shape[1] - 1, rgb.shape[0] - 1])
            predictor = SAM2ImagePredictor(generator.predictor.model)
            predictor.set_image(rgb)
            bitmaps, scores, _ = predictor.predict(
                point_coords=np.array([[x, y]], dtype=np.float32),
                point_labels=np.array([1], dtype=np.int32), multimask_output=True,
            )
            rles = mask_to_rle_pytorch(torch.from_numpy(bitmaps.astype(bool)))
            candidates = [{"segmentation": rle, "area": int(bitmap.sum()),
                           "predicted_iou": float(score), "stability_score": float(score)}
                          for bitmap, score, rle in zip(bitmaps, scores, rles, strict=True)]
        torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - started
        candidates.sort(key=lambda item: (item["area"], -item["predicted_iou"]), reverse=True)
        folder = output / f"frame-{index:02d}"
        folder.mkdir(exist_ok=True)
        masks = []
        for number, item in enumerate(candidates[:MAX_MASKS]):
            path = folder / f"mask-{number:02d}.png"
            bitmap = rle_to_mask(item["segmentation"])
            png = Image.fromarray(bitmap.astype(np.uint8) * 255)
            bounds = png.getbbox()
            if bounds is None:
                continue
            x0, y0, x1, y1 = bounds
            png.save(path)
            masks.append({"path": str(path), "area": item["area"], "bbox": [x0, y0, x1 - x0, y1 - y0],
                          "predicted_iou": item["predicted_iou"],
                          "stability_score": item["stability_score"]})
        report.append({"index": index, "width": rgb.shape[1], "height": rgb.shape[0],
                       "inference_seconds": round(inference_seconds, 3),
                       "masks": masks})
    return {"gpu": torch.cuda.get_device_name(), "runtime": torch.version.hip,
            "load_seconds": round(load_seconds, 3),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "frames": report}


def main():
    from server.vision.native_gpu_lease import acquire_worker_gpu, add_peer_arguments, peer_ports
    from server.vision.object3d_http_server import probe

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-port", required=True, type=int)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--vision-job")
    parser.add_argument("--gpu-budget-mib", type=int, default=0)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    add_peer_arguments(parser)
    args = parser.parse_args()

    spec = json.loads(args.job.read_text(encoding="utf-8"))
    _lease = acquire_worker_gpu(probe, args.gateway_port, args.vision_job, args.gpu_budget_mib,
                                peers=peer_ports(args))
    try:
        result = segment([Path(path) for path in spec["frames"]], Path(spec["output_dir"]),
                         args.source, args.checkpoint, spec.get("point"))
    except torch.OutOfMemoryError:
        if not args.vision_job:
            raise
        result = {"out_of_memory": True, "error": "SAM 2 exceeded its GPU memory budget."}
    args.job.with_suffix(".result.json").write_text(json.dumps(result), encoding="utf-8")
    # The caller waits for process exit before it submits a reconstruction.


if __name__ == "__main__":
    main()

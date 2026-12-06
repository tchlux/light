"""Load the Meta pointmap pipeline from the prepared Windows source."""

from importlib import import_module
import os
from pathlib import Path
import sys

import numpy as np


def inference_factory(source):
    if not (source / "sam3d_objects" / "__init__.py").is_file():
        raise RuntimeError("Prepare the native SAM 3D source before starting the worker.")
    os.environ["LIDRA_SKIP_INIT"] = "true"
    os.environ["ATTN_BACKEND"] = "sdpa"
    os.environ["SPARSE_ATTN_BACKEND"] = "sdpa"
    os.environ["SPARSE_BACKEND"] = "spconv"
    os.environ["SPCONV_ALGO"] = "auto"
    sys.path.insert(0, str(source))
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap
    import_module("moge.model.v1")

    class Inference:
        def __init__(self, config_file, compile=False):
            config = OmegaConf.load(config_file)
            config.rendering_engine = "pytorch3d"
            config.compile_model = compile
            config.workspace_dir = os.path.dirname(config_file)
            depth_checkpoint = Path(config_file).resolve().parent.parent / "moge-vitl" / "model.pt"
            if depth_checkpoint.is_file():
                config.depth_model.model.pretrained_model_name_or_path = str(depth_checkpoint)
            # Pipeline settings and checkpoint files are deployment assets.
            self._pipeline = instantiate(config)
            if not isinstance(self._pipeline, InferencePipelinePointMap):
                raise ValueError("Use the official SAM 3D pointmap pipeline and checkpoints.")

        @staticmethod
        def merge_mask_to_rgba(image, mask):
            return np.concatenate((image[..., :3], mask[..., None].astype(np.uint8) * 255), axis=-1)

    return Inference

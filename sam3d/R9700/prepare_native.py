"""Prepare the pinned SAM 3D sources for Gaussian inference on Windows."""

import argparse
from importlib.util import find_spec
from pathlib import Path
import shutil


MODULES = "sam3d_objects/model/backbone/tdfy_dit/modules"
PIPELINE = "sam3d_objects/pipeline"
REPRESENTATIONS = "sam3d_objects/model/backbone/tdfy_dit/representations"


def prepare(source, destination):
    if not (source / "sam3d_objects" / "__init__.py").is_file() or source == destination:
        raise ValueError("Use the upstream clone and a separate native destination.")
    shutil.copytree(source / "sam3d_objects", destination / "sam3d_objects", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    moge = find_spec("moge")
    if moge is None or not moge.origin:
        raise RuntimeError("Run preparation with MoGe installed in the Windows worker environment.")
    shutil.copytree(Path(moge.origin).parent, destination / "moge", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))

    def edit(file, old, new):
        path = destination / file
        content = path.read_text(encoding="utf-8")
        if content.count(old) != 1:
            raise RuntimeError(f"The pinned source block is absent or ambiguous in {file}.")
        path.write_text(content.replace(old, new, 1), encoding="utf-8")

    basic = f"{MODULES}/sparse/basic.py"
    edit(basic, "from spconv.pytorch import SparseConvTensor as SparseTensorData",
         "from sam3d.R9700.native_sparse import SparseConvTensor as SparseTensorData")
    path = destination / basic
    content = path.read_text(encoding="utf-8")
    start = content.index("            new_data = SparseTensorData(\n", content.index("    def replace("))
    start = content.index("            new_data = SparseTensorData(\n", start + 1)
    end = content.index("        new_tensor = SparseTensor(", start)
    edit(basic, content[start:end], "            new_data = self.data.replace(feats, coords)\n")
    edit(basic, "                spatial_shape = list(coords.max(0)[0] + 1)[1:]",
         "                spatial_shape = (coords.amax(0)[1:] + 1).tolist()")

    conv = destination / f"{MODULES}/sparse/conv/conv_spconv.py"
    content = conv.read_text(encoding="utf-8").replace("import spconv.pytorch as spconv",
                                                       "from sam3d.R9700 import native_sparse as spconv")
    conv.write_text(content, encoding="utf-8")
    (destination / f"{MODULES}/sparse/attention/masked_sdpa.py").write_text(
        "from sam3d.R9700.native_attention import masked_sdpa\n", encoding="utf-8"
    )

    # Skip imports for the optional mesh decoder and renderers in this build.
    pipe = f"{PIPELINE}/inference_pipeline.py"
    edit(pipe, "from sam3d_objects.model.backbone.tdfy_dit.utils import postprocessing_utils\n", "")
    edit(pipe, '        if "mesh" in outputs:\n', '        if "mesh" in outputs:\n'
         '            from sam3d_objects.model.backbone.tdfy_dit.utils import postprocessing_utils\n')
    edit(pipe, """            slat_decoder_mesh = self.init_slat_decoder_mesh(
                slat_decoder_mesh_config_path, slat_decoder_mesh_ckpt_path
            )""", "            slat_decoder_mesh = None")
    edit(pipe, "        model = instantiate(config)\n",
         '        with torch.device("cpu"):\n            model = instantiate(config)\n')
    edit("sam3d_objects/model/io.py", "            map_location=device,\n            weights_only=False,\n",
         "            map_location=device,\n            weights_only=False,\n            mmap=True,\n")
    edit(f"{REPRESENTATIONS}/__init__.py", "from .mesh import MeshExtractResult\n",
         """
def __getattr__(name):
    if name == "MeshExtractResult":
        from .mesh import MeshExtractResult
        return MeshExtractResult
    raise AttributeError(name)
""")

    utils = f"{PIPELINE}/inference_utils.py"
    path = destination / utils
    content = path.read_text(encoding="utf-8")
    start = content.index("from sam3d_objects.pipeline.layout_post_optimization_utils import (")
    end = content.index("\n)", start) + 2
    edit(utils, content[start:end], "")
    edit(utils, "import open3d as o3d\n", "from __future__ import annotations\n")
    edit(utils, "import torch\nimport numpy as np\nfrom __future__ import annotations",
         "from __future__ import annotations\n\nimport torch\nimport numpy as np")
    edit(utils, "from pytorch3d.structures import Meshes\n", "")

    pointmap = f"{PIPELINE}/inference_pipeline_pointmap.py"
    edit(pointmap, "from pytorch3d.renderer import look_at_view_transform\n", "")
    edit(pointmap, """    r3_to_p3d_R, r3_to_p3d_T = look_at_view_transform(
        eye=np.array([[0, 0, -1]]),
        at=np.array([[0, 0, 0]]),
        up=np.array([[0, -1, 0]]),
        device=device,
    )""", """    r3_to_p3d_R = torch.diag(torch.tensor([-1., -1., 1.], device=device))[None]
    r3_to_p3d_T = torch.tensor([[0., 0., 1.]], device=device)""")
    # The Windows ROCm wheel omits distributed training classes.
    edit("moge/model/utils.py",
         "bucket: torch.distributed.GradBucket",
         'bucket: "torch.distributed.GradBucket"')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.destination.resolve())


if __name__ == "__main__":
    main()

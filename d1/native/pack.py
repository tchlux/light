"""Make lossless, layer-sized shards of the pinned d1 checkpoint for the HIP engine."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

D1 = Path(__file__).resolve().parents[1]
SOURCE_SHA = "b5e573687315e82ea80f4f7dd8d76b5cec3b6ee97e3509fd0493cfebb203719f"


def unpack_matrix(data, base, indices, values):
    rows = data.shape[0]
    count = data.size // 3 * 2
    literal = data.ravel()[:count].astype(np.uint16)
    exps = data.ravel()[count:]
    exponent = np.empty(count, dtype=np.uint16)
    exponent[::2] = (exps & 15) + base
    exponent[1::2] = (exps >> 4) + base
    restored = (exponent << 7) | ((literal & 128) << 8) | (literal & 127)
    restored[indices] = values
    return restored.reshape(rows, -1)


def matrix(output, name, weight):
    bits = weight.view(torch.uint16).numpy()
    exponent = ((bits >> 7) & 255).astype(np.uint8)
    histogram = np.bincount(exponent.ravel(), minlength=256)
    base = int(np.convolve(histogram, np.ones(16, dtype=np.int64), "valid").argmax())
    outside = np.flatnonzero((exponent < base) | (exponent > base + 15)).astype(np.int32)
    literal = ((bits & 127) | ((bits >> 8) & 128)).astype(np.uint8)
    nibble = (exponent.ravel() - base) & 15
    exps = nibble[::2] | (nibble[1::2] << 4)
    data = np.concatenate((literal.ravel(), exps)).reshape(bits.shape[0], -1)
    # Verify each packed matrix including the rare exponent exceptions.
    values = bits.ravel()[outside]
    restored = unpack_matrix(data, base, outside, values)
    if not np.array_equal(restored, bits):
        raise ValueError(f"BF16 round trip failed for {name}")
    output[name] = torch.from_numpy(data)
    output[name + ".base"] = torch.tensor(base, dtype=torch.int32)
    output[name + ".idx"] = torch.from_numpy(outside)
    output[name + ".val"] = torch.from_numpy(values).view(torch.bfloat16)


def pack(path, output, cpu=False):
    source = path / "model.safetensors"
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SOURCE_SHA:
            raise ValueError("The checkpoint does not match the pinned d1 release")
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((path / "config.json").read_text())
    with tempfile.TemporaryDirectory(dir=output) as tmp, safe_open(source, framework="pt") as weights:
        staging = Path(tmp)
        files = []
        for tower, name in (("language_model", "text"), ("vision_tower", "vision")):
            vision = name == "vision"
            top = "model." + tower + "."
            kinds = config["vision_config" if vision else "text_config"]["layer_types"]
            for layer, kind in enumerate(kinds):
                prefix = f"{top}layers.{layer}."
                def get(tensor):
                    return weights.get_tensor(prefix + tensor + ".weight")
                shard = {k: get(k) for k in ("operator_norm", "ffn_norm")}
                if not vision:
                    shard.update({k: get(k) for k in ("post_operator_norm", "post_ffn_norm")})
                dense = {"up": torch.cat((get("feed_forward.w1"), get("feed_forward.w3"))),
                         "down": get("feed_forward.w2")}
                if cpu:
                    shard.update(dense)
                else:
                    for key, weight in dense.items():
                        matrix(shard, key, weight)
                if kind == "conv":
                    shard["filter"] = get("conv.spatial_conv" if vision else "conv.conv")
                    shard["project"] = get("conv.in_proj")
                    shard["out"] = get("conv.out_proj")
                else:
                    projections = ["q_proj", "k_proj", "v_proj"] + ([] if vision else ["gate_proj"])
                    shard["project"] = torch.cat([get("self_attn." + k) for k in projections])
                    shard["out"] = get("self_attn.out_proj" if vision else "self_attn.o_proj")
                    for letter in "qk":
                        shard[letter] = get("self_attn." + letter + ("_layernorm" if vision else "_norm"))
                if cpu:
                    for key in ("up", "down", "project", "out"):
                        w = shard[key]
                        shard[key] = w.reshape(-1, 16, w.shape[1]).transpose(1, 2).contiguous()
                filename = f"{name}-{layer:02}.safetensors"
                save_file(shard, staging / filename)
                files.append(filename)
        misc = {k.removeprefix("model."): weights.get_tensor(k) for k in weights.keys()
                if ".layers." not in k and "embed_tokens" not in k}
        save_file(misc, staging / "top.safetensors")
        files.append("top.safetensors")
        for filename in files:
            (staging / filename).replace(output / filename)
        manifest = staging / "manifest.json"
        manifest.write_text(json.dumps({"format": 1, "device": "cpu" if cpu else "cuda",
                                        "checkpoint_sha256": SOURCE_SHA, "shards": files}, indent=2))
        manifest.replace(output / manifest.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu", action="store_true", help="Write BF16 CPU shards for read-only mapping.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    pack(args.model_dir, args.output or D1 / ".runtime/native" / ("cpu-weights" if args.cpu else "weights"), args.cpu)

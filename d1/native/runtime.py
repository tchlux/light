"""Bind Liquid's prompt, image processor and calibrated answer API to the C++ towers."""
from functools import lru_cache
from importlib import import_module
from itertools import groupby
import json
from pathlib import Path
import struct
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.vision_utils import get_vision_position_ids

from .pack import SOURCE_SHA

BUILD = Path(__file__).resolve().parents[1] / ".runtime/native"


def embedding_map(path):
    # A copy-on-write mapping of the entire checkpoint charges Windows commit
    # for 3.57 GiB. Only map the embedding region, with read-only protection.
    with path.open("rb") as source:
        length, = struct.unpack("<Q", source.read(8))
        info = json.loads(source.read(length))["model.language_model.embed_tokens.weight"]
    begin, end = info["data_offsets"]
    if info["dtype"] != "BF16" or info["shape"] != [128000, 2048] or end - begin != 128000 * 2048 * 2:
        raise ValueError("Unexpected d1 embedding layout")
    return np.memmap(path, mode="r", dtype="<u2", offset=8 + length + begin, shape=tuple(info["shape"]))


def cpu_shard(path):
    # CPU kernels only read parameters. Use a shared read-only mapping so Windows
    # can reclaim clean pages without charging private commit for the model.
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        fields = json.loads(f.read(length))
    data = np.memmap(path, mode="r", dtype=np.uint8)
    result = {}
    for name, field in fields.items():
        begin, end = field["data_offsets"]
        if field["dtype"] != "BF16":
            raise ValueError(f"Unexpected tensor type in {path}: {name}")
        bits = data[8 + length + begin:8 + length + end].view("<u2").reshape(field["shape"])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            result[name] = torch.from_numpy(bits).view(torch.bfloat16)
    return result


def load(path, resident=False, device="cuda", build=BUILD):
    torch.classes.load_library(str(build / ("d1_cpu_engine.dll" if device == "cpu" else "d1_engine.dll")))
    weights = build / ("cpu-weights" if device == "cpu" else "weights")
    manifest = json.loads((weights / "manifest.json").read_text())
    if manifest["format"] != 1 or manifest["checkpoint_sha256"] != SOURCE_SHA or manifest.get("device","cuda") != device:
        raise RuntimeError("Rebuild the native weights with d1/native/pack.py")
    # Import the pinned release's registered tokenizer/processor and answer code.
    cls = get_class_from_dynamic_module("modeling_d1_lfm3_vl.D1Model", path, local_files_only=True)
    package = cls.__module__.rsplit(".", 1)[0]
    runner = import_module(package + ".runner")
    prompt = import_module(package + ".prompt")
    pointers = import_module(package + ".pointer")
    calibration = import_module(package + ".calibration").Calibration
    config = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)

    class Native(runner.SlotReader, runner.SystemOneApi):
        run = runner.SystemOne.run
        _batches = runner.SystemOne._batches

        def __init__(self):
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.bos = self.tokenizer.bos_token
            self.lead = prompt.default_lead(config.model_type, self.tokenizer)
            self.state_style, self.system, self.option_style = prompt.DEFAULT_STATE_STYLE, prompt.DEFAULT_SYSTEM, "desc"
            self.calibration = calibration.load(str(path / "calibration.json"))
            self.processor = None
            self.token_budget = 65536
            self._serve(config)
            top = weights / "top.safetensors"
            self.top = cpu_shard(top) if device == "cpu" else load_file(top, device=device)
            self.text = self.tower("text", config.text_config, "language_model")
            self.vision = None
            self.embedding = embedding_map(path / "model.safetensors")

        def tower(self, name, section, prefix):
            layers = []
            for i in range(len(section.layer_types)):
                file = weights / f"{name}-{i:02}.safetensors"
                if device == "cpu":
                    layers.append(cpu_shard(file))
                    continue
                with safe_open(file, framework="pt") as shard:
                    tensors = {key: shard.get_tensor(key) for key in shard.keys()}
                    for key in ("up", "down"):
                        indices = tensors[key + ".idx"].numpy()
                        if indices.size and (indices.min() < 0 or indices.max() >= tensors[key].numel() // 3 * 2):
                            raise ValueError(f"Invalid BF16 exception index in {name} layer {i}")
                    tensors = {k: v if k.endswith(".base") else v.cuda() for k, v in tensors.items()}
                    if resident:
                        for key in ("up", "down"):
                            tensors[key] = torch.ops.light_d1.expand_matrix(
                                tensors.pop(key), tensors.pop(key + ".idx"), tensors.pop(key + ".val"),
                                tensors.pop(key + ".base").item())
                    layers.append(tensors)
            if resident and device == "cuda":
                torch.cuda.empty_cache()
            return torch.classes.light_d1.Tower(layers, self.top[prefix + ".embedding_norm.weight"], self.top)

        def _load_processor(self):
            return runner.auto_processor(str(path))

        def picture(self, pixels, grid):
            if self.vision is None:
                self.vision = self.tower("vision", config.vision_config, "vision_tower")
            pos = get_vision_position_ids(grid, 2).to(device)
            return self.vision.vision(pixels.to(device, torch.bfloat16), pos, grid.flatten().tolist())

        def hidden(self, seqs):
            width = max(len(seq[2]) for seq in seqs)
            pad = self.tokenizer.pad_token_id or 0
            ids = np.array([seq[2] + [pad] * (width-len(seq[2])) for seq in seqs], dtype=np.int64)
            tokens = torch.from_numpy(ids)
            inputs = [seq[6] for seq in seqs]
            media = self.media.batch(inputs, tokens) if any(inputs) else {}
            x = self.rows(ids.ravel())
            for key, grid, placeholder in (("pixel_values", "image_grid_thw", config.image_token_id),
                                           ("pixel_values_videos", "video_grid_thw", config.video_token_id)):
                if key in media:
                    features = self.picture(media[key], media[grid])
                    at = (tokens.flatten() == placeholder).nonzero().flatten()
                    if len(at) != len(features):
                        raise ValueError("The media features and placeholder count differ")
                    x.index_copy_(0, at.to(device), features)
            sizes = [[sum(1 for _ in group) for _, group in groupby(seq[4])] for seq in seqs]
            return self.text.text(x, sizes).view(len(seqs), width, -1)

        @lru_cache(maxsize=4)
        def output_rows(self, ids):
            return self.rows(ids)

        def rows(self, ids):
            return torch.from_numpy(self.embedding[np.asarray(ids, dtype=np.intp)]).view(torch.bfloat16).to(device)

        def _slot_logits(self, seqs, batch, slots, pointer):
            hidden = self.hidden([seqs[b] for b in batch])
            selected = torch.stack([hidden[r][pos] for r, _, _, pos in slots])
            positions = None
            code_slots = range(len(slots))
            if pointer is not None:
                width = pointer["width"]
                states = hidden[pointer["rows"].to(hidden.device), :width]
                positions = pointers.read_logits(selected, states, pointer)
                code_slots = pointer["code_slots"].tolist()
            if not code_slots:
                return [], positions
            tables = [prompt.readout_table(self.tokenizer, slots[j][2]) for j in code_slots]
            grouped = {}
            for j, table in enumerate(tables):
                grouped.setdefault(id(table), []).append(j)
            ids = tuple(dict.fromkeys(i for rows in grouped.values() for i in tables[rows[0]][0]))
            projection = F.linear(selected[list(code_slots)], self.output_rows(ids)).float().cpu().numpy()
            offsets = {token: i for i, token in enumerate(ids)}
            scores = []
            for rows in grouped.values():
                tokens, forms, _ = tables[rows[0]]
                values = projection[np.ix_(rows, [offsets[i] for i in tokens])]
                scores.append((rows, values[:, forms].max(-1).astype(np.float64)))
            return scores, positions

        def _readouts(self, qs, scores, tempered):
            # The full-vocabulary log normalizer cancels in the option softmax.
            answers = [None] * len(qs)
            for rows, values in scores:
                values /= np.array([self.calibration.temperature(qs[j]) if tempered[j] else 1.0 for j in rows])[:, None]
                exps = np.exp(values - values.max(-1, keepdims=True))
                for j, p in zip(rows, (exps / exps.sum(-1, keepdims=True)).tolist()):
                    answers[j] = p
            return answers

    return Native()

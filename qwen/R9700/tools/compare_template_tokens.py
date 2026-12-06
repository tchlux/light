"""Compare Light probe token IDs with a reference tokenizer for the same prompt."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path


def reference_ids(binary: Path, model: Path, prompt: Path) -> list[int]:
    command = [str(binary), "-m", str(model), "-f", str(prompt), "--ids",
               "--no-bos", "--show-count", "--offline"]
    completed = subprocess.run(command, check=True, capture_output=True,
                               text=True)
    match = re.search(r"(?m)^\s*(\[[0-9, ]+\])\s*$", completed.stdout)
    if not match:
        raise RuntimeError("tokenizer output did not contain an ID list")
    return [int(value) for value in ast.literal_eval(match.group(1))]


def first_difference(left: list[int], right: list[int]) -> int | None:
    common = 0
    while common < min(len(left), len(right)) and left[common] == right[common]:
        common += 1
    return common if common < min(len(left), len(right)) else None


def common_prefix_length(left: list[int], right: list[int]) -> int:
    common = 0
    while common < min(len(left), len(right)) and left[common] == right[common]:
        common += 1
    return common


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--light-probe", required=True, type=Path)
    parser.add_argument("--reference-prompt", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()

    probe = json.loads(args.light_probe.read_text(encoding="utf-8"))
    light_prompt = probe["prompt"]
    light_ids = [int(value) for value in probe["token_ids"]]
    reference_prompt = args.reference_prompt.read_text(encoding="utf-8")
    light_bytes = light_prompt.encode("utf-8")
    reference_bytes = reference_prompt.encode("utf-8")
    if light_bytes != reference_bytes:
        prompt_match = False
        prompt_first_difference = next(
            (index for index, (left, right) in enumerate(
                zip(light_bytes, reference_bytes)) if left != right),
            min(len(light_bytes), len(reference_bytes)))
    else:
        prompt_match = True
        prompt_first_difference = None

    tokenizer_ids = reference_ids(args.tokenizer, args.model, args.reference_prompt)
    light_prompt_path = args.light_probe.with_suffix(".prompt.txt")
    light_prompt_path.write_text(light_prompt, encoding="utf-8", newline="")
    light_prompt_ids = reference_ids(args.tokenizer, args.model, light_prompt_path)
    result = {
        "renderer": probe.get("template_renderer"),
        "contract": probe.get("template_contract"),
        "prompt_bytes": len(light_prompt.encode("utf-8")),
        "prompt_sha256": hashlib.sha256(light_prompt.encode("utf-8")).hexdigest(),
        "reference_prompt_sha256": hashlib.sha256(
            reference_prompt.encode("utf-8")).hexdigest(),
        "prompt_match": prompt_match,
        "prompt_first_difference_byte": prompt_first_difference,
        "light_token_count": len(light_ids),
        "reference_token_count": len(tokenizer_ids),
        "light_vs_reference_common_prefix": common_prefix_length(light_ids, tokenizer_ids),
        "light_vs_reference_first_difference": first_difference(light_ids, tokenizer_ids),
        "light_vs_reference_same": light_ids == tokenizer_ids,
        "reference_tokenizer_on_light_prompt_count": len(light_prompt_ids),
        "reference_tokenizer_on_light_prompt_same_as_reference": light_prompt_ids == tokenizer_ids,
    }
    if result["light_vs_reference_first_difference"] is not None:
        index = result["light_vs_reference_first_difference"]
        result["light_token_at_difference"] = light_ids[index] if index < len(light_ids) else None
        result["reference_token_at_difference"] = tokenizer_ids[index] if index < len(tokenizer_ids) else None
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

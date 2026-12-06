"""Compare Light telemetry generation IDs with a reference completion."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any


def reference_ids(binary: Path, model: Path, text: str, directory: Path) -> list[int]:
    prompt = directory / "reference-generated-for-compare.txt"
    prompt.write_text(text, encoding="utf-8", newline="")
    command = [str(binary), "-m", str(model), "-f", str(prompt), "--ids",
               "--no-bos", "--show-count", "--offline"]
    completed = subprocess.run(command, check=True, capture_output=True,
                               text=True)
    match = re.search(r"(?m)^\s*(\[[0-9, ]+\])\s*$", completed.stdout)
    if not match:
        raise RuntimeError("tokenizer output did not contain an ID list")
    return [int(value) for value in ast.literal_eval(match.group(1))]


def light_terminal(path: Path, request_id: int) -> dict[str, Any]:
    found: dict[str, Any] | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("event") != "terminal_state_reached" or event.get("request_id") != request_id:
            continue
        found = event.get("data", {})
    if found is None:
        raise RuntimeError(f"no terminal event for request {request_id}")
    return found


def common_prefix(left: list[int], right: list[int]) -> int:
    index = 0
    while index < min(len(left), len(right)) and left[index] == right[index]:
        index += 1
    return index


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--light-telemetry", required=True, type=Path)
    parser.add_argument("--request-id", required=True, type=int)
    parser.add_argument("--reference-response", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()

    telemetry_files = sorted(args.light_telemetry.glob("*.jsonl"))
    if not telemetry_files:
        raise RuntimeError("no Light telemetry JSONL file found")
    light = light_terminal(telemetry_files[-1], args.request_id)
    reference = json.loads(args.reference_response.read_text(encoding="utf-8"))
    reference_text = reference.get("content", "")
    reference_tokens = reference_ids(args.tokenizer, args.model, reference_text,
                                     args.reference_response.parent)
    light_tokens = [int(value) for value in light.get("generated_token_ids", [])]
    eos = 248046
    if eos in light_tokens:
        light_tokens = light_tokens[:light_tokens.index(eos)]
    first = common_prefix(light_tokens, reference_tokens)
    result = {
        "light_finish": light.get("finish_reason"),
        "light_prompt_tokens": light.get("usage", {}).get("prompt_tokens"),
        "reference_prompt_tokens": reference.get("timings", {}).get("prompt_n"),
        "light_output_tokens": len(light_tokens),
        "reference_output_tokens": len(reference_tokens),
        "common_prefix_tokens": first,
        "first_difference": first if first < min(len(light_tokens), len(reference_tokens)) else None,
        "same": light_tokens == reference_tokens,
        "light_text": light.get("response_text"),
        "reference_text": reference_text,
    }
    if result["first_difference"] is not None:
        result["light_token_at_difference"] = light_tokens[first]
        result["reference_token_at_difference"] = reference_tokens[first]
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

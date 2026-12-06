"""Compare token IDs for two rendered prompts with a selected GGUF tokenizer."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from pathlib import Path


def ids(binary: Path, model: Path, prompt: Path) -> list[int]:
    command = [str(binary), "-m", str(model), "-f", str(prompt), "--ids",
               "--no-bos", "--show-count", "--offline"]
    completed = subprocess.run(command, check=True, capture_output=True,
                               text=True)
    match = re.search(r"(?m)^\s*(\[[0-9, ]+\])\s*$", completed.stdout)
    if not match:
        raise RuntimeError("tokenizer output did not contain an ID list")
    return [int(value) for value in ast.literal_eval(match.group(1))]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--actual", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    args = parser.parse_args()
    actual = ids(args.tokenizer, args.model, args.actual)
    reference = ids(args.tokenizer, args.model, args.reference)
    common = 0
    while common < min(len(actual), len(reference)) and actual[common] == reference[common]:
        common += 1
    print(json.dumps({"actual_tokens": len(actual),
                      "reference_tokens": len(reference),
                      "common_prefix_tokens": common,
                      "first_difference": common if common < min(len(actual), len(reference)) else None,
                      "same": actual == reference}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


"""Download the pinned Liquid release and verify file contents before promotion."""
import hashlib
import json
import argparse
from pathlib import Path
import subprocess
from urllib.request import urlopen


REVISION = "8d1a2371d74692795ed438fef5c425f2978c80f0"
BASE = "https://huggingface.co/LiquidAI/d1-2B"


def verified(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    if "lfs" in entry:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == entry["lfs"]["sha256"]
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == entry["blobId"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    model = parser.parse_args().model_dir.resolve()
    with urlopen(f"https://huggingface.co/api/models/LiquidAI/d1-2B/revision/{REVISION}?blobs=true") as res:
        manifest = json.load(res)
    if manifest["sha"] != REVISION:
        raise ValueError("Unexpected model revision")
    model.mkdir(parents=True, exist_ok=True)
    for entry in manifest["siblings"]:
        name = entry["rfilename"]
        if "/" in name or name.startswith("."):
            continue
        target = model / name
        if verified(target, entry):
            continue
        partial = target.with_suffix(target.suffix + ".part")
        print(name, flush=True)
        url = f"{BASE}/resolve/{REVISION}/{name}?download=true"
        if not verified(partial, entry):
            command = ["curl.exe", "-fsSL", "--retry", "3", "-o", str(partial)]
            resumed = partial.exists() and partial.stat().st_size < entry["size"]
            if resumed:
                attempt = subprocess.run(command + ["-C", "-", url])
                if attempt.returncode and attempt.returncode != 33:
                    attempt.check_returncode()
            if not resumed or not verified(partial, entry):
                subprocess.run(command + [url], check=True)
                if not verified(partial, entry):
                    raise ValueError(f"Verification failed for {name}")
        partial.replace(target)


if __name__ == "__main__":
    main()

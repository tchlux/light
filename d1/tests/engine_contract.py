"""Record typed outputs on grouped, multimodal and boundary cases for engine comparisons."""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import ImageOps
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qualify import TEXT, cases, data_url, demand, test_image


def requests():
    prepared = cases()
    yield from prepared.items()
    image = test_image()
    small = ImageOps.mirror(image)
    small.thumbnail((224, 160))
    crop = image.crop((0, 0, image.width // 2, image.height // 2))
    frames = [data_url(frame) for frame in (small, small.rotate(180), small)]
    questions = {"cats": {"type": "noul", "instructions": "Are cats visible?"}}
    yield "mixed-images", {"media": [{"type": "image", "image": data_url(f)} for f in (crop, small)],
                           "questions": questions}
    yield "changing-video", {"media": [{"type": "video", "video": frames, "fps": 2.5}], "questions": questions}
    questions = prepared["extract"]["questions"]
    yield "64-questions", {"id": "groups", "state": {"invoice": prepared["extract"]["state"]},
                           "questions": {f"{name}-{i}": question for i in range(16) for name, question in questions.items()}}
    yield "over-limit", {**TEXT, "state": " blue" * 8192}


def check(actual, expected, path=""):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            check(actual[key], value, f"{path}/{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected)):
            check(a, e, f"{path}/{i}")
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=0, abs_tol=1e-6), (path, actual, expected)
    else:
        assert actual == expected, (path, actual, expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing", type=Path, help="Record per-case wall time and device.")
    parser.add_argument("--compare", type=Path, help="Check every returned field against a reference capture.")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    records = {}
    timing = {}
    for name, payload in requests():
        started = perf_counter()
        if name == "over-limit":
            request = Request(base + "/v1/decide", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            try:
                with urlopen(request):
                    raise AssertionError("Worker admitted an oversized packed sequence")
            except HTTPError as e:
                assert e.code == 400
                records[name] = {"status": e.code, "error": json.load(e)["error"]["code"]}
            continue
        out = demand(base, "/v1/decide", payload)
        assert out.get("id") == payload.get("id") and set(out["answers"]) == set(payload["questions"])
        records[name] = {key: out[key] for key in ("answers", "usage")}
        timing[name] = {"seconds": perf_counter() - started, "execution_device": out.get("execution_device"),
                        "input_tokens": out["usage"]["input_tokens"]}
        if args.timing:
            args.timing.write_text(json.dumps(timing, indent=2))
        print(name, round(timing[name]["seconds"], 2), flush=True)
    args.output.write_text(json.dumps(records, indent=2))
    if args.compare:
        check(records, json.loads(args.compare.read_text()))


if __name__ == "__main__":
    main()

"""Exercise the LAN contract, time warm decisions and record allocator and adapter usage."""
import argparse
import base64
from io import BytesIO
import json
import os
from math import isclose
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parent
TEXT = {"state": "My invoice contains a duplicate charge. Please refund the second charge.",
        "questions": {"team": {"type": "choice", "instructions": "Which team should handle this request?",
                               "criteria": {"billing": "Invoices and refunds", "technical": "Software faults"}}}}


def call(url, payload=None):
    request = Request(url, data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        # A single near-limit envelope runs to completion on CPU even if it takes minutes.
        timeout = 900 if url.endswith("/v1/decide") else 180
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"{error.code} {error.read().decode()}") from error


def demand(base, path, payload):
    deadline = perf_counter() + 240
    while True:
        try:
            return call(base + path, payload)
        except RuntimeError as exc:
            if not str(exc).startswith("503") or perf_counter() >= deadline:
                raise
            sleep(2)


def data_url(frame):
    output = BytesIO()
    frame.save(output, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode()


def test_image():
    path = os.environ.get("LIGHT_D1_TEST_IMAGE")
    if not path:
        raise ValueError("Set LIGHT_D1_TEST_IMAGE to the local model test image.")
    with Image.open(path) as image:
        return image.convert("RGB")


def text_cases():
    return {
        "one": TEXT,
        "three": {**TEXT, "questions": {**TEXT["questions"],
                  "refund": {"type": "noul", "instructions": "Does the customer ask for a refund?"},
                  "priority": {"type": "score", "instructions": "How urgent is this?",
                               "criteria": ["routine", "important", "critical"]}}},
        "extract": {"state": "Invoice 41. Amount due: USD 120. Due date: 2026-12-16.",
                    "questions": {"due": {"type": "date", "instructions": "What is the due date?"},
                                  "amount": {"type": "number", "instructions": "What amount is due?"},
                                  "identifier": {"type": "text", "instructions": "What is the invoice identifier?"},
                                  "topics": {"type": "choice", "multiple": True, "instructions": "Which details appear?",
                                             "criteria": {"date": "Due date", "amount": "Amount", "name": "Customer name"}}}},
        "long": {**TEXT, "state": " blue" * 8020},
    }


def cases():
    image = test_image()
    small = image.copy()
    small.thumbnail((288, 288))
    video = {"type": "video", "video": [data_url(small)] * 4, "fps": 2}
    return {
        **text_cases(),
        "picture": {"media": [{"type": "image", "image": data_url(image)}],
                    "questions": {"remote": {"type": "box", "instructions": "Where is the remote control on the left?"},
                                  "cats": {"type": "boxes", "instructions": "Every cat.", "max": 4},
                                  "count": {"type": "number", "instructions": "How many cats?", "range": [0, 10], "step": 1},
                                  "airplane": {"type": "box", "instructions": "Where is the airplane?"}}},
        "video": {"media": [video], "questions": {"cats": {"type": "noul", "instructions": "Does the video show cats?"}}},
        "localize": {"media": [{"type": "image", "image": data_url(image)}],
                     "questions": {"remote": {"type": "box", "instructions": "Where is the remote control on the left?"}}},
    }


def capacity_cases():
    source = test_image()
    photo = data_url(source.resize((1280, 1280)))
    frame = data_url(source.resize((384, 384)))
    return {
        "four_large_photos": {**TEXT, "state": " blue" * 1680,
                              "media": [{"type": "image", "image": photo}] * 4},
        "sixteen_video_frames": {**TEXT, "state": " blue" * 6500,
                                 "media": [{"type": "video", "video": [frame] * 16, "fps": 2}]},
        "four_packed_rows": {"state": " blue" * 1670, "questions": {
            str(i): {"type": "noul", "instructions": "Is blue mentioned?"} for i in range(64)}},
    }


def verify(name, case, result):
    answers = result["answers"]
    if (result["model"] != "LiquidAI/d1-2B" or result["output_tokens"] != 0
            or set(answers) != set(case["questions"])):
        raise AssertionError(f"{name}: model, usage or answer keys changed")
    if name == "three":
        route, levels = answers["team"], answers["priority"]
        expected = sum(int(i) * p for i, p in levels["probabilities"].items())
        assert isclose(levels["score"], expected)
        assert route["probability"] == route["probabilities"][route["choice"]]
    if name == "extract":
        assert answers["amount"]["number"] == 120 and answers["due"]["date"] == "2026-12-16"
        assert set(answers["topics"]["choices"]) == {"date", "amount"}
    if name == "picture":
        assert answers["count"]["number"] == answers["cats"]["count"] == 2
        assert answers["airplane"]["box"] is None
    if name == "localize":
        box = answers["remote"]["box"]
        reference = dict(top=.15, bottom=.24, left=.06, right=.28)
        assert all(abs(box[edge] - value) <= .03 for edge, value in reference.items())
    if name == "video":
        assert answers["cats"]["noul"] > .5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--capacity", action="store_true", help="Exercise large admitted image, video and grouped text batches.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    workloads = capacity_cases() if args.capacity else cases()
    report = {"cases": {}}
    for name, case in workloads.items():
        answer = demand(url, "/v1/decide", case)
        verify(name, case, answer)
        begin = perf_counter()
        for _ in range(args.repeats):
            call(url + "/v1/decide", case)
        seconds = perf_counter() - begin
        sleep(1.1)
        adapter = call("http://127.0.0.1:8081/manager/status")["adapter_memory"]
        health = call(url + "/health")
        entry = {"answer": answer, "requests": args.repeats, "seconds": seconds,
                 "requests_per_second": args.repeats / seconds,
                 "questions_per_second": args.repeats * len(case["questions"]) / seconds,
                 "gpu_memory": health["gpu_memory"], "host_memory": health.get("host_memory"),
                 "backend": health.get("backend"), "native_weights": health.get("native_weights"), "adapter": adapter}
        print(name, json.dumps(entry), flush=True)
        report["cases"][name] = entry
        args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

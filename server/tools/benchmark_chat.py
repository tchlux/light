"""Measure complete chat waves at the HTTP endpoint using one shared clock."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
from threading import Barrier
from time import perf_counter, sleep


WORKLOADS = {
    "qwen-ordinary": ("Qwen3.8-27B", 8, 128, "none"),
    "qwen-dflash": ("Qwen3.8-27B", 3, 512, "none"),
    "inkling-ordinary": ("Inkling-2-Mini", 8, 128, "none"),
    "inkling-burst": ("Inkling-2-Mini", 384, 72, 0.0),
}


def chat(port, model, cap, effort, index, burst):
    if burst:
        prompt = f"{327 + index} times {2 + index % 17}. Explain."
    else:
        prompt = f"List the integers from {index + 1} to {index + 600}, one per line. Output only numbers."
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_completion_tokens": cap,
        "reasoning_effort": effort,
        "temperature": 0.75,
        "top_k": 32,
        "top_p": 0.93,
        "presence_penalty": 0.5,
        "seed": 31000 + index,
    }
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(body),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            return response.status, None, response.read().decode(errors="replace")

        finish = None
        tokens = None
        digest = hashlib.sha256()
        while line := response.readline():
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]" and finish and tokens is not None:
                return 200, (tokens, finish, digest.hexdigest()), None
            event = json.loads(payload)
            if event.get("error"):
                raise RuntimeError(event["error"])
            if event.get("usage"):
                tokens = event["usage"]["completion_tokens"]
            for choice in event.get("choices", ()):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta", {})
                for key in ("content", "reasoning_content"):
                    digest.update((delta.get(key) or "").encode())
        raise RuntimeError("Stream ended without a completion marker, finish reason, or usage")
    finally:
        connection.close()


def get_json(port, path):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read().decode(errors="replace"))
        return json.load(response)
    finally:
        connection.close()


def warm(port, model, effort):
    deadline = perf_counter() + 240
    while True:
        status, _, error = chat(port, model, 8, effort, 1000, False)
        if status == 200:
            return
        if status != 503 or perf_counter() >= deadline:
            raise RuntimeError(f"Warmup failed: HTTP {status} {error}")
        sleep(5)


def wave(port, model, clients, cap, effort, burst):
    gate = Barrier(clients + 1)
    before = get_json(port, "/manager/status")

    def request(index):
        gate.wait(timeout=60)
        status, result, error = chat(port, model, cap, effort, index, burst)
        if status != 200:
            raise RuntimeError(f"Timed request {index}: HTTP {status} {error}")
        return result

    with ThreadPoolExecutor(max_workers=clients) as executor:
        requests = [executor.submit(request, index) for index in range(clients)]
        start = perf_counter()
        gate.wait(timeout=60)
        results = [item.result() for item in requests]
        elapsed = perf_counter() - start
    after = get_json(port, "/manager/status")
    if not before["engine_pid"] or (before["engine_pid"], before["generation"]) != (
        after["engine_pid"], after["generation"]
    ):
        raise RuntimeError("Worker changed during the wave")
    tokens = sum(item[0] for item in results)
    return {"requests": clients, "seconds": elapsed, "completion_tokens": tokens,
            "tokens_per_second": tokens / elapsed,
            "finish_reasons": dict(Counter(item[1] for item in results)),
            "content_hashes": [item[2] for item in results]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    model, clients, cap, effort = WORKLOADS[args.workload]
    burst = args.workload == "inkling-burst"
    warm(args.port, model, effort)
    if burst:
        slots = get_json(args.port, "/health").get("short_request_concurrency", 0)
        if slots < clients:
            raise RuntimeError(f"The worker fitted {slots} short-request slots. This wave requires {clients}.")
    waves = []
    for _ in range(args.rounds):
        sample = wave(args.port, model, clients, cap, effort, burst)
        waves.append(sample)
        print(f"{args.workload}: {sample['tokens_per_second']:.2f} tokens/s", flush=True)
    tokens = sum(item["completion_tokens"] for item in waves)
    seconds = sum(item["seconds"] for item in waves)
    output = {"workload": args.workload, "model": model, "clients": clients,
              "completion_cap": cap, "reasoning_effort": effort,
              "tokens_per_second": tokens / seconds, "waves": waves}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

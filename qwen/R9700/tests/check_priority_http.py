"""Check resource backfill and live preemption on a ready Light manager."""
import argparse
import json
import time
import urllib.error
import urllib.request
from uuid import uuid4


def check(base):
    label = uuid4().hex
    jobs = []

    def api(path, method="GET", body=None, tag=None, expected=200):
        headers = {"Content-Type": "application/json"}
        if tag:
            headers["X-Request-ID"] = label + tag
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(base + path, data, headers, method=method)
        try:
            response = urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            result = json.load(response)
            assert response.status == expected, (method, path, response.status, result)
            return result

    def submit(tag, budget, limit, priority=None):
        body = dict(prompt="Count upwards from one: one, two,", max_generated_tokens=limit,
                    total_context_tokens=budget, ignore_eos=True)
        if priority is not None:
            body["priority"] = priority
        row = api("/v1/generate", "POST", body, tag, 202)
        jobs.append(row["request_id"])
        return jobs[-1]

    def read(id):
        return api(f"/v1/requests/{id}")

    def change(id, priority):
        row = api(f"/v1/requests/{id}", "PATCH", {"priority": priority})
        assert row == {"request_id": id, "priority": priority}

    def until(id, predicate):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            row = read(id)
            if predicate(row):
                return row
            assert row["status"] in ("waiting", "admitted", "prefilling", "decoding"), row["status"]
            time.sleep(.03)
        raise TimeoutError(id)

    def stream_chat(capacity, interrupt):
        body = dict(model="Qwen3.8-27B", messages=[dict(role="user", content=
                    "Write the numbers from 1 through 1000, one number on each line.")],
                    reasoning_effort="none", max_tokens=192, priority=3, stream=True,
                    stream_options={"include_usage": True}, temperature=.7, seed=123)
        headers = {"Content-Type": "application/json", "X-Request-ID": label + "chat"}
        request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), headers)
        parts, usage, done = [], None, False
        with urllib.request.urlopen(request, timeout=120) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                data = line[6:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                assert "error" not in chunk, chunk
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk["choices"]:
                    content = choice["delta"].get("content")
                    if content:
                        parts.append(content)
                if interrupt and parts:
                    view = api("/v1/requests")
                    chat = next(row for row in view if row["client_request_id"] == label + "chat")
                    assert chat["priority"] == 3
                    urgent = submit("urgent", capacity, 192, 4)
                    until(chat["request_id"], lambda row: row.get("paused"))
                    until(urgent, lambda row: row["status"] == "completed")
                    interrupt = False
        assert done and usage and parts and not interrupt
        return "".join(parts), usage

    capacity = api("/health")["max_context_tokens"]
    assert capacity >= 4096
    try:
        a = submit("A", capacity - 1024, 1024, 10)
        until(a, lambda row: row["status"] == "decoding")
        b = submit("B", capacity, 1024, 5)
        assert read(b)["status"] == "waiting"
        c = submit("C", 512, 16)
        assert until(c, lambda row: row["status"] == "completed")["priority"] == 0
        assert read(b)["status"] == "waiting"
        view = {row["request_id"]: row for row in api("/v1/requests")}
        assert view[a]["status"] == "decoding" and view[b]["queue_position"] == 1
        assert view[a]["client_request_id"] == label + "A"
        print("C finished while A was decoding and higher-priority B was waiting.", flush=True)

        change(b, 20)
        paused_a = until(a, lambda row: row.get("paused"))
        assert paused_a["generated_tokens"]
        until(b, lambda row: row["status"] == "decoding")
        change(b, 1)
        until(b, lambda row: row.get("paused"))
        result = until(a, lambda row: row["status"] == "completed")
        assert result["generated_tokens"][:len(paused_a["generated_tokens"])] == paused_a["generated_tokens"]
        result_b = until(b, lambda row: row["status"] == "completed")
        assert len(result_b["generated_tokens"]) == 1024
        reference = api("/v1/generate", "POST", dict(prompt="Count upwards from one: one, two,",
                        max_generated_tokens=1024, ignore_eos=True, wait=True))
        assert result["generated_tokens"] == result_b["generated_tokens"] == reference["generated_tokens"]
        print("Both resumed completions matched all 1024 uninterrupted token IDs.", flush=True)
        api(f"/v1/requests/{c}", "PATCH", {"priority": 1}, expected=409)
        api(f"/v1/requests/{c}", "PATCH", {"priority": -1}, expected=400)
        api("/v1/requests/1", "PATCH", {"priority": 1}, expected=404)
        interrupted = stream_chat(capacity, True)
        assert interrupted == stream_chat(capacity, False)
        print("Seeded chat resumed on the original stream with identical text and usage.", flush=True)
    finally:
        for id in jobs:
            if read(id)["status"] in ("waiting", "admitted", "prefilling", "decoding"):
                api(f"/v1/requests/{id}", "DELETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8081")
    check(parser.parse_args().url.rstrip("/"))

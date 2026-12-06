"""Exercise uncapped output growth and both preemption outcomes on an idle Light backend."""
import argparse
import json
import time
import urllib.request


def check(base):
    def api(path, body=None, method=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(base + path, data, {"Content-Type": "application/json"}, method=method)
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.load(response)

    prompt = "Count upwards from one: one, two,"
    ids = []

    def submit(**options):
        row = api("/v1/generate", dict(prompt=prompt, ignore_eos=True, **options))
        ids.append(row["request_id"])
        return ids[-1]

    def read(request_id):
        return api(f"/v1/requests/{request_id}")

    def until(request_id, predicate):
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            row = read(request_id)
            if predicate(row):
                return row
            assert row["status"] in ("waiting", "admitted", "prefilling", "decoding"), row["status"]
            time.sleep(.05)
        raise TimeoutError(request_id)

    def cancel(request_id):
        api(f"/v1/requests/{request_id}", method="DELETE")
        return until(request_id, lambda r: r["status"] == "cancelled")

    assert not api("/v1/requests"), "Run against an idle server"
    metrics = api("/metrics")
    capacity = metrics["kv_total_tokens"]
    assert capacity >= 4096
    assert metrics["kv_free_tokens"] + metrics["gpu_prefix_resident_tokens"] == capacity
    try:
        reference_id = submit(max_generated_tokens=2400)
        row = until(reference_id, lambda r: r["status"] == "completed")
        reference = row["generated_tokens"]
        prompt_tokens = row["context_tokens"] - len(reference)
        for peer_priority in (0, 10):
            ceiling = prompt_tokens + 2241
            grower = submit(total_context_tokens=ceiling) if peer_priority else submit()
            initial = until(grower, lambda r: len(r["generated_tokens"]) >= 64)
            assert initial["elastic_output"]
            assert initial["requested_tokens"] == prompt_tokens + 1024
            assert initial["reserved_tokens"] == (prompt_tokens + 1024 + 255) // 256 * 256
            peer = submit(max_generated_tokens=1600, total_context_tokens=capacity - initial["reserved_tokens"],
                          priority=peer_priority)
            until(peer, lambda r: r["status"] == "decoding")
            victim = grower if peer_priority else peer
            paused = until(victim, lambda r: r["paused"])
            assert paused["generated_tokens"]
            if victim == grower:
                assert paused["reserved_tokens"] == initial["reserved_tokens"] + 1024
                until(peer, lambda r: r["status"] == "completed")
            grown = until(grower, lambda r: len(r["generated_tokens"]) >= 2112)
            expected = (ceiling + 255) // 256 * 256 if peer_priority else initial["reserved_tokens"] + 2048
            assert grown["reserved_tokens"] == expected
            assert grown["generated_tokens"][:2112] == reference[:2112]
            if peer_priority:
                finished = until(grower, lambda r: r["status"] == "completed")
                assert finished["generated_tokens"] == reference[:2241]
                assert finished["requested_tokens"] == ceiling
            else:
                cancel(grower)
            result = until(peer, lambda r: r["status"] == "completed")
            assert result["generated_tokens"] == reference[:1600]
            checked = (2241 if peer_priority else 2112) + 1600
            print(f"priority={peer_priority}: correct victim, two block extensions, {checked} token IDs matched",
                  flush=True)
        after = api("/metrics")
        assert after["kv_free_tokens"] == capacity
        assert after["context_pauses"] >= metrics["context_pauses"] + 2
        assert after["context_resumes"] >= metrics["context_resumes"] + 2
    finally:
        for request_id in ids:
            if read(request_id)["status"] in ("waiting", "admitted", "prefilling", "decoding"):
                cancel(request_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8082")
    check(parser.parse_args().url.rstrip("/"))

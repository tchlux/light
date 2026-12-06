"""Exercise an already running DFlash server; writes a JSON evidence file."""
import concurrent.futures
import http.client
import json
import pathlib
import sys
import time

HOST, PORT = "127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8188
REPORT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("dflash-http.json")


def request(name, maximum=32, **options):
    body = dict(model="Qwen3.8-27B", messages=[dict(role="user", content=
        "Print the integers from 1 to 300, one per line. Output only the numbers.")],
        max_tokens=maximum, reasoning_effort="none", temperature=.7, top_p=.95,
        top_k=20, presence_penalty=0, seed=20260919)
    body.update(options)
    conn = http.client.HTTPConnection(HOST, PORT, timeout=180)
    begin = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    response = conn.getresponse()
    assert response.status == 200, (name, response.status, response.read())
    chunks, first, done = [], None, False
    if body.get("stream"):
        while line := response.readline():
            if not line.startswith(b"data: "):
                continue
            raw = line[6:].strip()
            if raw == b"[DONE]":
                done = True
                break
            chunk = json.loads(raw)
            chunks.append(chunk)
            if first is None and any(c.get("delta", {}).get("content") for c in chunk.get("choices", [])):
                first = time.perf_counter()
        assert done, (name, "missing stream terminator")
        usage = next(c["usage"] for c in chunks if "usage" in c)
        finish = next(c["finish_reason"] for x in chunks for c in x.get("choices", []) if c.get("finish_reason"))
        text = "".join(c.get("delta", {}).get("content", "") for x in chunks for c in x.get("choices", []))
    else:
        result = json.load(response)
        usage = result["usage"]
        finish = result["choices"][0]["finish_reason"]
        text = result["choices"][0]["message"]["content"]
    end = time.perf_counter()
    conn.close()
    assert 0 < usage["completion_tokens"] <= maximum, (name, usage)
    assert finish in ("stop", "length"), (name, finish)
    if finish == "length":
        assert usage["completion_tokens"] == maximum, (name, usage)
    row = dict(name=name, options=body, usage=usage, finish=finish, text=text,
               wall_seconds=end-begin, stream_decode_seconds=end-first if first else None)
    if first:
        row["client_decode_tokens_per_second"] = (usage["completion_tokens"]-1)/(end-first)
    print(json.dumps({k:v for k,v in row.items() if k not in ("text", "options")}), flush=True)
    return row


if len(sys.argv) > 3 and sys.argv[3] == "ar":
    rows = [request("ar-greedy", 16, temperature=0),
            request("ar-stochastic-stream", 512, stream=True, stream_options={"include_usage": True},
                messages=[dict(role="system", content="You are a helpful assistant."),
                          dict(role="user", content="Print the integers from 1 to 300, one per line. Output only the numbers.")])]
    REPORT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("PASS: ordinary decode with DFlash disabled", flush=True)
    sys.exit(0)

rows = []
for maximum in (1, 2, 16, 17, 33):
    rows.append(request(f"length-{maximum}", maximum))
rows.append(request("stream-512", 512, stream=True, stream_options={"include_usage": True}))
rows.append(request("stream-fixture-512", 512, stream=True, stream_options={"include_usage": True},
    messages=[dict(role="system", content="You are a helpful assistant."),
              dict(role="user", content="Print the integers from 1 to 300, one per line. Output only the numbers.")]))
rows.append(request("top-k-full", 24, top_k=248320, presence_penalty=1.5))
rows.append(request("top-k-40", 24, top_k=40, presence_penalty=-.5))
rows.append(request("greedy", 40, temperature=0, presence_penalty=1.5))
rows.append(request("eos", 128, messages=[dict(role="user", content="Reply with exactly the word OK.")]))
assert rows[-1]["finish"] == "stop", "EOS was not honored"
repeat = request("repeat-seed", 33)
assert repeat["text"] == rows[4]["text"], "same-seed request changed after state reuse"
rows.append(repeat)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    rows.extend(pool.map(lambda i: request(f"queued-{i}", 64, seed=i), (1, 2)))
# Close an active stream, then prove that a new request can run.
conn = http.client.HTTPConnection(HOST, PORT, timeout=180)
body = dict(model="Qwen3.8-27B", messages=[dict(role="user", content="List all integers from 1 to 2000.")],
            max_tokens=4096, temperature=.7, stream=True, reasoning_effort="none")
conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
response = conn.getresponse()
assert response.status == 200
while line := response.readline():
    if b'"content"' in line:
        break
response.close()
conn.close()
rows.append(request("after-cancel", 32))
rows.append(request("context-over-2048", 64, messages=[dict(role="user", content=
    "Context note. " * 750 + "Print integers 1 through 30, one per line.")]))
assert rows[-1]["usage"]["prompt_tokens"] > 2048
REPORT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(f"PASS: {len(rows)} HTTP cases; evidence: {REPORT}", flush=True)

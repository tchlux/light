"""Measure completed Inkling output and d1 answers over one shared wall interval."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from qualify import call, cases, demand, text_cases


def chat(i, tokens):
    return {"model": "Inkling-2-Mini", "messages": [{"role": "user", "content":
            f"Count from {i * 1000 + 1} to {i * 1000 + 1000}, one number per line. Continue until finished."}],
            "temperature": 0, "reasoning_effort": "none", "max_tokens": tokens}


def run(light, d1, clients, tokens, case, rate=0, burst=0, calls_per_client=1, observe_drain=False):
    mixed = case is not None
    producers = burst or int(mixed)
    barrier = threading.Barrier(clients + 1 + producers)
    done = threading.Event()
    draining = threading.Event()
    def generate(i):
        barrier.wait()
        tokens_out = completed = rejected = 0
        for _ in range(calls_per_client):
            if draining.is_set():
                break
            try:
                tokens_out += call(light + "/v1/chat/completions", chat(i, tokens))["usage"]["completion_tokens"]
                completed += 1
            except RuntimeError as exc:
                if not observe_drain or not str(exc).startswith("503 "):
                    raise
                rejected += 1
                draining.set()
        return tokens_out, completed, rejected
    def decisions(i):
        barrier.wait()
        if burst:
            request_id = f"shared-invoice-{i}"
            result = call(d1 + "/v1/decide", {**case, "id": request_id})
            assert result["id"] == request_id and set(result["answers"]) == set(case["questions"])
            return result["execution_device"], time.perf_counter()
        count = 0
        due = time.perf_counter()
        while not done.is_set():
            if rate:
                while (remaining := due - time.perf_counter()) > 0 and not done.is_set():
                    time.sleep(min(remaining, 0.005))
                if done.is_set():
                    break
            call(d1 + "/v1/decide", case)
            count += 1
            if rate:
                due = max(due + 1/rate, time.perf_counter())
        return count
    with ThreadPoolExecutor(max_workers=clients+producers) as pool:
        gens = [pool.submit(generate, i) for i in range(clients)]
        scoring = [pool.submit(decisions, i) for i in range(producers)]
        start = time.perf_counter()
        barrier.wait()
        try:
            light_responses = [f.result() for f in gens]
            generated = sum(r[0] for r in light_responses)
        finally:
            done.set()
        scored = [f.result() for f in scoring]
        count = len(scored) if burst else sum(scored)
        wall = time.perf_counter() - start
    result = {"tokens": generated, "decisions": count, "seconds": wall,
              "tokens_per_second": generated/wall, "decisions_per_second": count/wall}
    if burst:
        result["devices"] = dict(Counter(device for device, _ in scored))
        result["seconds_to_last_decision"] = max(t for _, t in scored) - start
    if observe_drain:
        result["light_completed_requests"] = sum(r[1] for r in light_responses)
        result["light_503_responses"] = sum(r[2] for r in light_responses)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--light", type=int, default=8081)
    parser.add_argument("--d1", type=int, default=8091)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warm-rounds", type=int, default=0, help="Run complete concurrent rounds before timing each mode.")
    parser.add_argument("--workloads", nargs="+", choices=("one", "picture", "video"), default=["one"])
    parser.add_argument("--resident", action="store_true", help="Measure an already resident pair.")
    parser.add_argument("--invoice-burst", action="store_true", help="Compare one Light wave alone and with 24 simultaneous invoices.")
    parser.add_argument("--calls-per-client", type=int, default=1, help="Chat requests per Inkling client during --invoice-burst.")
    parser.add_argument("--observe-drain", action="store_true", help="Measure warm CPU sharing, then an invoice burst. Count HTTP 503s without retrying.")
    parser.add_argument("--rates", type=float, nargs="+", help="Offer this many d1 requests/s for each workload, in order.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.calls_per_client < 1 or (args.calls_per_client != 1 and not (args.invoice_burst or args.observe_drain)):
        parser.error("--calls-per-client needs a positive count and a burst measurement")
    if args.rates and (len(args.rates) != len(args.workloads) or any(not (0 < r < float("inf")) for r in args.rates)):
        parser.error("--rates requires one finite positive rate per workload")
    light, d1 = [f"http://127.0.0.1:{p}" for p in (args.light, args.d1)]
    report = {"clients": args.clients, "max_tokens": args.tokens, "warm_rounds": args.warm_rounds}
    if args.rates:
        report["offered_rates"] = dict(zip(args.workloads, args.rates))
    def snapshot():
        ls, ds = [call(base + "/manager/status") for base in (light, d1)]
        try:
            health = call(light + "/health") if ls["engine_ready"] and not ls.get("host_draining") else {}
        except RuntimeError as exc:
            if not args.observe_drain or not str(exc).startswith("503 "):
                raise
            health = {}
        primary = ds.get("cpu", ds)
        worker = call(d1 + "/health") if primary["engine_ready"] else {}
        return {"light_pid": ls["engine_pid"], "d1_pid": primary["engine_pid"], "d1_gpu_pid": ds["engine_pid"],
                "light_state": ls["state"], "light_last_stop_reason": ls["last_stop_reason"],
                "d1_gpu_generation": ds["generation"], "d1_gpu_requests": worker.get("gpu_requests"),
                "d1_backend": worker.get("backend"), "native_weights": worker.get("native_weights"),
                "d1_primary_host_memory": worker.get("host_memory"), "d1_primary_gpu_memory": worker.get("gpu_memory"),
                "d1_primary_gpu_runtime_initialized": worker.get("gpu_runtime_initialized"),
                "adapter_used_bytes": ls["adapter_memory"]["used_bytes"],
                "pool_rows": health.get("shared_kv_backing_rows", health.get("kv_capacity_tokens"))}
    if args.observe_drain:
        fixtures = text_cases()
        demand(d1, "/v1/decide", fixtures["one"])
        demand(light, "/v1/chat/completions", chat(0, 8))
        report["before"] = snapshot()
        assert report["before"]["d1_backend"] == "cpu" and not report["before"]["d1_gpu_pid"]
        report["calls_per_client_during_burst"] = args.calls_per_client
        for name, case, count in (("inkling_only", None, 0), ("mixed_cpu", fixtures["one"], 0), ("overflow", fixtures["extract"], 24)):
            serving = call(light + "/manager/status")
            clients = args.clients if serving["engine_ready"] and not serving.get("host_draining") else 0
            if not clients and not count:
                raise RuntimeError(f"Inkling drained before {name}")
            report[name] = run(light, d1, clients, args.tokens, case, burst=count,
                               calls_per_client=args.calls_per_client if count else 1, observe_drain=True)
            args.output.write_text(json.dumps(report, indent=2))
        report["after"] = snapshot()
        args.output.write_text(json.dumps(report, indent=2))
        return
    demand(light, "/v1/chat/completions", chat(0, 8))
    status = call(d1 + "/manager/status")
    if args.invoice_burst:
        demand(d1, "/v1/decide", text_cases()["one"])
        before = snapshot()
        assert before["d1_backend"] == "cpu" and not before["d1_gpu_pid"], "Start with the GPU helper unloaded"
        report["before"] = before
        report["calls_per_client"] = args.calls_per_client
        report["inkling_only"] = run(light, d1, args.clients, args.tokens, None, calls_per_client=args.calls_per_client)
        report["mixed"] = run(light, d1, args.clients, args.tokens, text_cases()["extract"], burst=24, calls_per_client=args.calls_per_client)
        deadline = time.monotonic() + 40
        while call(d1 + "/manager/status")["engine_running"] and time.monotonic() < deadline:
            time.sleep(0.2)
        after = report["after"] = snapshot()
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        assert before["light_pid"] == after["light_pid"] and before["pool_rows"] == after["pool_rows"]
        assert after["d1_gpu_pid"] == 0 and set(report["mixed"]["devices"]) == {"cpu", "gpu"}
        return
    if not args.resident and status.get("cpu", status)["engine_running"]:
        raise RuntimeError("Start this benchmark with d1 unloaded.")
    workloads = cases() if any(name != "one" for name in args.workloads) else text_cases()
    modes = [] if args.resident else [("inkling_only", None, 0)]
    modes += [("mixed" if k == "one" else "mixed_" + k, workloads[k], r)
              for k, r in zip(args.workloads, args.rates or [0]*len(args.workloads))]
    initial_pid = snapshot()["light_pid"]
    for mode, case, rate in modes:
        if case:
            demand(d1, "/v1/decide", case)
            demand(light, "/v1/chat/completions", chat(0, 8))
        for _ in range(args.warm_rounds):
            run(light, d1, args.clients, args.tokens, case, rate)
        start = snapshot()
        runs = [run(light, d1, args.clients, args.tokens, case, rate) for _ in range(args.rounds)]
        wall = sum(r["seconds"] for r in runs)
        result = {"before": start, "after": snapshot(), "runs": runs,
                  "tokens_per_second": sum(r["tokens"] for r in runs)/wall,
                  "decisions_per_second": sum(r["decisions"] for r in runs)/wall}
        if case:
            result["questions_per_second"] = result["decisions_per_second"] * len(case["questions"])
        report[mode] = result
        args.output.write_text(json.dumps(report, indent=2))
        print(mode, json.dumps(result), flush=True)
        if result["after"]["light_pid"] != initial_pid:
            raise RuntimeError("Inkling restarted during d1 admission.")


if __name__ == "__main__":
    main()

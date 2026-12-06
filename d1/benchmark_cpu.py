"""Measure CPU-first d1 and a queue crossing on the public endpoint."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, sleep

from qualify import call, cases, demand, text_cases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("solo", "burst", "cpu-burst"),
                    help="cpu-burst measures the same burst with the GPU disabled by the current memory profile.")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--cpu-port", type=int, default=8094)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    health = f"http://127.0.0.1:{args.cpu_port}/health"
    fixtures = cases() if args.mode == "solo" else text_cases()
    demand(base, "/v1/decide", fixtures["one"])
    before = call(base + "/manager/status")
    assert not before["engine_running"], "Start with the GPU worker unloaded"
    disabled = before["memory_profile_disabled"]
    if args.mode != "solo":
        assert disabled == (args.mode == "cpu-burst"), "Select the matching GPU profile before the burst"
    report = {"mode": args.mode, "cases": {}, "before": call(health), "memory_policy": before["memory_policy"]}
    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.mode == "solo":
        for key, repetitions in (("one", 8), ("three", 4), ("extract", 4), ("localize", 2), ("picture", 2), ("video", 3)):
            payload = fixtures[key]
            sample = call(base + "/v1/decide", payload)
            start = perf_counter()
            for _ in range(repetitions):
                result = call(base + "/v1/decide", payload)
                assert result["execution_device"] == "cpu"
            elapsed = perf_counter() - start
            s = call(base + "/manager/status")
            assert s["generation"] == before["generation"] and not s["engine_running"]
            report["cases"][key] = {"requests": repetitions, "seconds": elapsed, "requests_per_second": repetitions/elapsed,
                "answers_per_second": repetitions*len(payload["questions"])/elapsed, "sample": sample, "worker": call(health)}
            print(key, round(repetitions/elapsed, 4), flush=True)
            save()
        return

    for count, key in ((3, "one"), (24, "extract")):
        stop = Event()
        samples = []
        def observe():
            while not stop.is_set():
                cpu = call(health)
                gpu = call(base + "/manager/memory")
                samples.append({"t": perf_counter()-start, "queue": cpu["queue_depth"], "seconds": cpu["queued_cpu_seconds"],
                    "requested": cpu["gpu_requested"], "cpu_active": cpu["cpu_active"], "gpu_active": cpu["gpu_active"],
                    "gpu_running": gpu["engine_running"], "gpu_ready": gpu["engine_ready"],
                    "cpu_host": cpu["host_memory"], "gpu_memory": (gpu.get("backend_health") or {}).get("gpu_memory"),
                    "gpu_host": (gpu.get("backend_health") or {}).get("host_memory")})
                stop.wait(0.20)
        def submit(i):
            result = call(base + "/v1/decide", {**fixtures[key], "id": f"{key}-{i}"})
            assert result["id"] == f"{key}-{i}" and set(result["answers"]) == set(fixtures[key]["questions"])
            return result["execution_device"]
        start = perf_counter()
        monitor = Thread(target=observe)
        monitor.start()
        try:
            with ThreadPoolExecutor(max_workers=count) as pool:
                devices = Counter(pool.map(submit, range(count)))
            elapsed = perf_counter() - start
        finally:
            stop.set()
            monitor.join()
        deadline = perf_counter() + 40
        while call(base + "/manager/status")["engine_running"] and perf_counter() < deadline:
            sleep(0.2)
        s = call(base + "/manager/status")
        report["cases"][key] = {"requests": count, "seconds": elapsed, "requests_per_second": count/elapsed,
                                "answers_per_second": count * len(fixtures[key]["questions"]) / elapsed,
                                "devices": dict(devices), "samples": samples, "worker": call(health),
                                "gpu_unloaded": not s["engine_running"], "seconds_to_release_after_burst": perf_counter()-start-elapsed}
        save()
        assert not s["engine_running"] and devices["cpu"]
        if key == "one" or disabled:
            assert not devices["gpu"] and s["generation"] == before["generation"]
        else:
            assert devices["gpu"] and any(x["seconds"] > 5 for x in samples)
        print(key, dict(devices), round(count/elapsed, 4), flush=True)
    report["next_device"] = call(base + "/v1/decide", fixtures["one"])["execution_device"]
    assert report["next_device"] == "cpu"
    save()


if __name__ == "__main__":
    main()

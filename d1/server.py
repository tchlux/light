"""Loopback d1 decision worker. The LAN manager owns residency and admission."""
import argparse
import base64
import binascii
import ctypes
import copy
from concurrent.futures import TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import os
import select
import socket
from pathlib import Path
import threading
import time
import traceback
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent

def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int)
    parser.add_argument("--model-dir", type=Path, required=True, help="Pinned d1 model directory.")
    parser.add_argument("--runtime-dir", type=Path, default=ROOT / ".runtime",
                        help="Directory for native libraries, packed weights, and caches.")
    parser.add_argument("--backend", choices=("cpu", "native", "reference"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--assist-manager-port", type=int, help="Local GPU admission manager for CPU overflow.")
    parser.add_argument("--gpu-queue-threshold-ms", type=int, default=5000)
    parser.add_argument("--native-weights", choices=("compact", "resident"), default="compact")
    parser.add_argument("--inkling-gap-ms", type=float, default=0, help="Maximum gap between decisions while Inkling serves requests.")
    parser.add_argument("--peer-port", type=int, default=8081)
    options = parser.parse_args()
    if options.port is None:
        options.port = 8094 if options.backend == "cpu" else 8092
    if options.backend == "cpu" and not 1 <= options.cpu_threads <= (os.cpu_count() or 1):
        parser.error("Invalid CPU thread count")
    if not 0 <= options.inkling_gap_ms <= 100:
        parser.error("--inkling-gap-ms must be between 0 and 100")
    if not 0 <= options.gpu_queue_threshold_ms <= 0xFFFFFFFF:
        parser.error("--gpu-queue-threshold-ms must be a nonnegative 32-bit value")
    return options


if __name__ == "__main__":
    options = arguments()
    runtime = options.runtime_dir.resolve()
    os.environ.setdefault("HF_HOME", str(runtime / "hf"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    if options.backend == "cpu":
        # Set visibility before importing either the model or its runtime.
        os.environ["HIP_VISIBLE_DEVICES"] = "-1"
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        for variable, folder in (("MIOPEN_USER_DB_PATH", "db"), ("MIOPEN_CUSTOM_CACHE_DIR", "cache")):
            path = runtime / "miopen" / folder
            path.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(variable, str(path))

import torch
from PIL import Image
from transformers import AutoModel
from decision_queue import DecisionQueue, GpuPeer, QueueFull, Stopping, batch_units

BODY_LIMIT = 16 * 1024**2
TOKEN_LIMIT = 8192
MODEL_ID = "LiquidAI/d1-2B"


def process_memory():
    if os.name != "nt":
        return {}
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
            (name, ctypes.c_size_t) for name in ("peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged",
                                                "nonpaged", "pagefile", "peak_pagefile", "private")]
    data = Counters()
    data.cb = ctypes.sizeof(data)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(data), data.cb):
        return {}
    return {"working_set_bytes": data.ws, "peak_working_set_bytes": data.peak_ws, "private_bytes": data.private}


def image_data(value):
    if not isinstance(value, str):
        raise ValueError("Provide each frame as a PNG or JPEG data URL.")
    header, _, data = value.partition(",")
    if header not in ("data:image/png;base64", "data:image/jpeg;base64"):
        raise ValueError("Expected a PNG or JPEG base64 data URL.")
    with Image.open(BytesIO(base64.b64decode(data, validate=True)), formats=("PNG", "JPEG")) as frame:
        if frame.width * frame.height > 8_000_000:
            raise ValueError("Each source frame must fit 8 megapixels.")
        return frame.convert("RGB")


def decode_media(items):
    if not isinstance(items, list) or len(items) > 4:
        raise ValueError("Supply up to four pictures or one video in media.")
    decoded = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each media item must be an object.")
        if item.get("type") == "image":
            decoded.append(image_data(item.get("image")))
            continue
        frames, fps = item.get("video"), item.get("fps")
        if (item.get("type") != "video" or len(items) != 1 or not isinstance(frames, list)
                or not 1 <= len(frames) <= 16 or type(fps) not in (int, float)
                or not math.isfinite(fps) or fps <= 0):
            raise ValueError("Supply one video with 1 to 16 image frames and a positive fps.")
        decoded.append({"type": "video", "fps": fps, "video": [image_data(f) for f in frames]})
    return decoded


class InklingSharing:
    """Leave a bounded GPU scheduling interval between adjacent decisions during live Inkling work."""
    def __init__(self, max_gap_ms, peer_port):
        self.limit = max_gap_ms / 1000
        self.url = f"http://127.0.0.1:{peer_port}/manager/status"
        self.finish = self.duration = self.next_poll = self.waited = 0.0
        self.busy = False

    def wait(self):
        now = time.perf_counter()
        due = self.finish + min(self.limit, self.duration)
        if due <= now:
            return
        if now >= self.next_poll:
            self.next_poll = now + 0.2
            try:
                with urlopen(self.url, timeout=0.025) as response:
                    status = json.load(response)
                self.busy = status.get("selected_model") == "Inkling-2-Mini" and (
                    status.get("active_requests", 0) > 0 or status.get("backend_active_requests", 0) > 0)
            except (OSError, ValueError):
                self.busy = False
        remaining = due - time.perf_counter()
        if self.busy and remaining > 0:
            time.sleep(remaining)
            self.waited += remaining

    def finished(self, start):
        self.finish = time.perf_counter()
        self.duration = self.finish - start


class Decisions:
    def __init__(self, path, backend, native_weights="compact", inkling_gap_ms=0, peer_port=8081,
                 runtime=ROOT / ".runtime"):
        self.cpu = backend == "cpu"
        if not self.cpu and (not torch.version.hip or not torch.cuda.is_available()):
            raise RuntimeError("d1 requires a ROCm GPU")
        self.gpu = None if self.cpu else torch.cuda.get_device_name()
        self.lock = threading.Lock()
        self.count = 0
        self.backend = backend
        self.native_weights = native_weights if backend == "native" else None
        self.sharing = InklingSharing(inkling_gap_ms, peer_port)
        if backend in ("native", "cpu"):
            from native.runtime import load
            self.engine = load(path, resident=native_weights == "resident", device="cpu" if self.cpu else "cuda",
                               build=runtime / "native")
        else:
            model = AutoModel.from_pretrained(str(path), trust_remote_code=True, local_files_only=True,
                                              dtype=torch.bfloat16).to("cuda").eval()
            self.engine = model.engine
        make_batches = self.engine._batches

        def bounded_batches(seqs):
            batches = make_batches(seqs)
            for batch in batches:
                if len(batch) * max(len(seqs[b][2]) for b in batch) > TOKEN_LIMIT:
                    raise ValueError(f"Packed input exceeds the {TOKEN_LIMIT}-token batch budget.")
            return batches

        self.engine._batches = bounded_batches
        self.queue = None
        if self.cpu:
            self.planner = copy.copy(self.engine)
            self.planner.tokenizer = copy.deepcopy(self.engine.tokenizer)
            self.planning = threading.Lock()
        with torch.inference_mode():
            self.engine.system_one("Ready.", {"ok": {"type": "noul", "instructions": "Ready?"}})
        if not self.cpu:
            torch.cuda.synchronize()
        self.memory = self.read_memory()

    def read_memory(self):
        if self.cpu:
            return dict.fromkeys(("allocated_bytes","reserved_bytes","peak_allocated_bytes","peak_reserved_bytes"),0)
        return {"allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved(),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved()}

    def metrics(self):
        result = {"ready": True, "pid": os.getpid(), "model": MODEL_ID, "gpu": self.gpu, "admitted": int(self.lock.locked()),
                "backend": self.backend, "queue_depth": 0, "decisions": self.count, "gpu_memory": self.memory,
                "host_memory": process_memory(), "native_weights": self.native_weights,
                "inkling_gap_ms": self.sharing.limit * 1000, "inkling_yield_seconds": self.sharing.waited}
        if self.queue:
            result.update(self.queue.stats())
            result["decisions"] += result["gpu_answers"]
            result.update(cpu_threads=torch.get_num_threads(), gpu_runtime_initialized=torch.cuda.is_initialized())
        return result

    @torch.inference_mode()
    def submit(self, payload, size):
        # Use the release tokenizer and media processor to measure the actual
        # padded language rows and vision patches before counting queued work.
        with self.planning:
            questions, media = self.inputs(payload)
            named = self.planner.named(questions)
            seqs = self.planner._sequences([(payload.get("state"), list(named.values()), media)])
            batches = self.planner._batches(seqs)
            language_work = sum(batch_units(len(batch), max(len(seqs[i][2]) for i in batch), not media)
                                for batch in batches)
            patches = sum(s[6][key].shape[0] for s in seqs for key in ("pixel_values", "pixel_values_videos")
                          if key in (s[6] or {}))
            kind = "text" if not media else ("video" if isinstance(media[0], dict) else "image")
        return self.queue.submit(payload, kind, max(1, language_work + 0.25*patches), size)

    @staticmethod
    def inputs(payload):
        questions = payload["questions"]
        if not isinstance(questions, dict) or not 1 <= len(questions) <= 64:
            raise ValueError("Provide 1 to 64 named questions.")
        for q in questions.values():
            if not isinstance(q, dict) or not isinstance(q.get("instructions"), str) or not q["instructions"].strip():
                raise ValueError("Each question needs written instructions.")
        media = decode_media(payload.get("media", []))
        if not media and "state" not in payload:
            raise ValueError("Supply state or media.")
        return questions, media

    @torch.inference_mode()
    def decide(self, payload):
        start = time.perf_counter()
        questions, media = self.inputs(payload)
        self.sharing.wait()
        work_start = time.perf_counter()
        result = self.engine.system_one(payload.get("state"), questions, media=media, score_readout="mean")
        self.sharing.finished(work_start)
        for a in result["answers"].values():
            if "choice" in a:
                a["probability"] = a["confidence"]
        self.count += len(questions)
        self.memory = self.read_memory()
        result.update(result["usage"], model=MODEL_ID, timing_ms=round((time.perf_counter() - start) * 1000, 3))
        if "id" in payload:
            result["id"] = payload["id"]
        return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def disconnected(self):
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def reply(self, status, data):
        body = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if status == 429:
            self.send_header("Retry-After", "1")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/health", "/metrics"):
            self.reply(200, self.server.decisions.metrics())
        elif self.path == "/gpu-demand" and self.server.decisions.queue:
            self.reply(200, {"needed": self.server.decisions.queue.stats()["gpu_requested"]})
        else:
            self.reply(404, {"error": {"code": "route_not_found"}})

    def do_POST(self):
        if self.path == "/shutdown":
            if self.server.decisions.queue:
                self.server.decisions.queue.close()
            self.reply(200, {"stopping": True})
            self.server.shutdown()
            return
        if self.path != "/v1/decide":
            self.reply(404, {"error": {"code": "route_not_found"}})
            return
        engine = self.server.decisions
        if not engine.queue and not engine.lock.acquire(blocking=False):
            self.reply(429, {"error": {"code": "scorer_busy"}})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= BODY_LIMIT:
                raise ValueError("Expected a JSON request of at most 16 MiB.")
            payload = json.loads(self.rfile.read(length))
            if engine.queue:
                job = engine.submit(payload, length)
                while True:
                    try:
                        result = job.future.result(timeout=0.5)
                        break
                    except FutureTimeout:
                        if job.future.done():
                            raise
                        if self.disconnected():
                            engine.queue.cancel(job)
                            return
            else:
                result = engine.decide(payload)
            status = 200
        except QueueFull:
            status, result = 429, {"error": {"code": "decision_queue_full"}}
        except Stopping:
            status, result = 503, {"error": {"code": "worker_stopping"}}
        except (KeyError, TypeError, ValueError, OSError, binascii.Error) as exc:
            status, result = 400, {"error": {"code": "invalid_request", "message": str(exc)}}
        except Exception as exc:
            traceback.print_exc()
            status, result = 500, {"error": {"code": "scorer_error", "message": str(exc)}}
        finally:
            if not engine.queue:
                engine.lock.release()
        self.reply(status, result)


if __name__ == "__main__":
    if options.backend == "cpu":
        torch.set_num_threads(options.cpu_threads)
        torch.set_num_interop_threads(1)
    decisions = Decisions(options.model_dir.resolve(), options.backend, options.native_weights,
                          options.inkling_gap_ms, options.peer_port, runtime)
    if decisions.cpu:
        peer = GpuPeer(options.assist_manager_port) if options.assist_manager_port else None
        decisions.queue = DecisionQueue(decisions.decide, {"text": 0.012, "image": 0.016, "video": 0.015}, peer,
                                        threshold_seconds=options.gpu_queue_threshold_ms / 1000)
    with ThreadingHTTPServer(("127.0.0.1", options.port), Handler) as server:
        server.decisions = decisions
        print(json.dumps(decisions.metrics()), flush=True)
        server.serve_forever()

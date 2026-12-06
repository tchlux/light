"""Schedule one CPU lane and one demand-loaded GPU lane for d1."""
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
import http.client
import json
from threading import Condition, Thread
from time import monotonic


class QueueFull(Exception):
    pass


class Stopping(Exception):
    pass


class GpuUnavailable(Exception):
    pass


def batch_units(rows, width, text_only):
    units = rows * width
    if text_only and width > 256:
        # Global attention is quadratic in row width. The coefficient fits the
        # 54-, 171- and 8,062-token CPU timings on the six-core reference CPU.
        units += units * (width - 256) / 2304
    return units


@dataclass(eq=False)
class Job:
    payload: dict
    kind: str
    units: float
    size: int
    received: float = field(default_factory=monotonic)
    future: Future = field(default_factory=Future)
    gpu_eligible: bool = True


class GpuPeer:
    def __init__(self, port):
        self.port = port

    def exchange(self, method, path, payload=None, timeout=1):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            connection.request(method, path, payload, {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def ready(self):
        status, memory = self.exchange("GET", "/manager/memory")
        return status == 200 and memory.get("gpu_accepting", False)

    def decide(self, payload):
        status, result = self.exchange("POST", "/internal/d1/overflow", json.dumps(payload).encode(), 180)
        if status in (429, 503):
            raise GpuUnavailable(result.get("error", {}).get("code", str(status)))
        if status != 200:
            raise RuntimeError(f"GPU manager returned HTTP {status}")
        return result


class DecisionQueue:
    max_pending = 32
    max_bytes = 128 * 1024**2

    def __init__(self, decide, rates, peer=None, *, threshold_seconds=5.0):
        self.decide, self.rates, self.peer = decide, dict(rates), peer
        self.threshold = threshold_seconds
        self.changed = Condition()
        self.pending = deque()
        self.cpu = self.gpu = None
        self.armed = self.closed = False
        self.crossings = self.cpu_count = self.gpu_count = self.gpu_answers = self.fallbacks = 0
        self.last_crossing = 0.0
        self.last_gpu_error = None
        self.retry_at = 0.0
        Thread(target=self.cpu_loop, daemon=True).start()
        if peer:
            Thread(target=self.gpu_loop, daemon=True).start()

    def seconds(self):
        return sum(job.units * self.rates[job.kind] for job in self.pending)

    def update(self):
        # Reserve the next CPU job before measuring the waiting queue. Even a
        # very expensive first request can never trigger GPU admission alone.
        if self.cpu is None and self.pending:
            self.cpu = self.pending.popleft()
        if not any(job.gpu_eligible for job in self.pending):
            self.armed = False
        elif self.peer and not self.armed and self.seconds() > self.threshold:
            self.armed = True
            self.crossings += 1
            self.last_crossing = self.seconds()
        self.changed.notify_all()

    def submit(self, payload, kind, units, size):
        job = Job(payload, kind, units, size)
        with self.changed:
            if self.closed:
                raise Stopping()
            if len(self.pending) >= self.max_pending or sum(j.size for j in self.pending) + size > self.max_bytes:
                raise QueueFull()
            self.pending.append(job)
            self.update()
        return job

    def cancel(self, job):
        with self.changed:
            if job in self.pending:
                self.pending.remove(job)
                job.future.cancel()
                self.update()

    def close(self):
        with self.changed:
            self.closed = True
            while self.pending:
                self.pending.popleft().future.set_exception(Stopping())
            self.armed = False
            self.changed.notify_all()

    def stats(self):
        with self.changed:
            return {"queue_depth": len(self.pending), "queued_cpu_seconds": self.seconds(),
                    "gpu_threshold_seconds": self.threshold, "gpu_requested": self.armed or self.gpu is not None,
                    "gpu_assist_configured": self.peer is not None, "admitted": int(self.cpu is not None) + int(self.gpu is not None),
                    "cpu_active": self.cpu is not None, "gpu_active": self.gpu is not None,
                    "cpu_requests": self.cpu_count, "gpu_requests": self.gpu_count, "gpu_answers": self.gpu_answers,
                    "gpu_fallbacks": self.fallbacks, "last_gpu_error": self.last_gpu_error,
                    "threshold_crossings": self.crossings,
                    "last_crossing_cpu_seconds": self.last_crossing, "cpu_seconds_per_unit": self.rates.copy()}

    @staticmethod
    def finish(job, result, start, device):
        result.update(execution_device=device, queue_ms=round(1000 * (start - job.received), 3))
        job.future.set_result(result)

    def cpu_loop(self):
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.cpu is not None or self.closed)
                job = self.cpu
                if job is None:
                    return
            start = monotonic()
            try:
                result = self.decide(job.payload)
                elapsed = monotonic() - start
                with self.changed:
                    self.rates[job.kind] = 0.8*self.rates[job.kind] + 0.2*elapsed/job.units
                    self.cpu_count += 1
                self.finish(job, result, start, "cpu")
            except Exception as exc:
                job.future.set_exception(exc)
            finally:
                with self.changed:
                    self.cpu = None
                    self.update()

    def gpu_loop(self):
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.armed or self.closed)
                if self.closed:
                    return
                remaining = self.retry_at - monotonic()
                if remaining > 0:
                    self.changed.wait_for(lambda: not self.armed or self.closed, timeout=remaining)
                    continue
            try:
                ready = self.peer.ready()
            except (OSError, http.client.HTTPException, ValueError):
                ready = False
            with self.changed:
                if not self.armed:
                    continue
                if not ready:
                    self.changed.wait_for(lambda: not self.armed or self.closed, timeout=0.25)
                    continue
                self.gpu = job = next(j for j in self.pending if j.gpu_eligible)
                self.pending.remove(job)
                self.update()
            start = monotonic()
            try:
                result = self.peer.decide(job.payload)
                with self.changed:
                    self.gpu_count += 1
                    self.gpu_answers += len(result["answers"])
                self.finish(job, result, start, "gpu")
            except Exception as exc:
                # A decision has no external effects. Keep its original caller
                # and FIFO position if admission changes or the worker exits.
                with self.changed:
                    self.fallbacks += 1
                    self.last_gpu_error = str(exc)
                    self.retry_at = monotonic() + 0.5
                    if self.closed:
                        job.future.set_exception(Stopping())
                    else:
                        job.gpu_eligible = isinstance(exc, GpuUnavailable)
                        self.pending.appendleft(job)
            finally:
                with self.changed:
                    self.gpu = None
                    self.update()

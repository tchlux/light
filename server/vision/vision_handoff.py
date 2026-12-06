"""Schedule vision jobs in arrival order across GPU turns."""

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from queue import Empty
import subprocess
import time
from typing import Callable
from uuid import uuid4

from .native_gpu_lease import VisionGameInterrupted, WindowsGpuLease, game_blocked
from .native_handoff import NativeWorkers, POLL_SECONDS, WAIT_SECONDS, WARM_SECONDS
from .windows_vision_job import VisionJob


BUDGET_MIB = {"sam2": 8704, "sam3d": 18432}


@dataclass
class Task:
    lane: str
    path: Path
    inputs: list[Path]
    on_running: Callable | None = None
    result: Future = field(default_factory=Future)
    exclusive: bool = False
    deadline: float = 0
    process: subprocess.Popen | None = None

    @property
    def report(self):
        return self.path / "result.json" if self.lane == "sam3d" else self.path.with_suffix(".result.json")


class VisionHandoff(NativeWorkers):
    def __init__(self, *args, parallel=False, **kwargs):
        self.parallel_vision = parallel
        self.pending = deque()
        self.active = {}
        self.gpu_lease = None
        self.vision_jobs = {}
        self.exclusive_lane = None
        super().__init__(*args, **kwargs)

    def submit_task(self, task):
        self.work.put(task)
        return task.result.result()

    def active_lanes(self):
        lanes = {}
        for name in BUDGET_MIB:
            task = self.active.get(name)
            lanes[name] = bool(task and task.process and task.process.poll() is None)
        return lanes

    def run(self, inputs, folder, on_running):
        paths = self.stage_inputs(inputs, folder)
        return self.submit_task(Task("sam3d", folder, paths, on_running))

    def segment(self, frames, output_dir, point=None):
        self.check_sam2()
        output_dir.mkdir()
        spec = self.storage / f"sam2-{uuid4().hex}.json"
        spec.write_text(json.dumps({"frames": list(map(str, frames)), "output_dir": str(output_dir),
                                    "point": point}), encoding="utf-8")
        try:
            return self.submit_task(Task("sam2", spec, []))
        finally:
            spec.unlink(missing_ok=True)
            spec.with_suffix(".result.json").unlink(missing_ok=True)

    def schedule(self):
        try:
            while True:
                try:
                    item = self.work.get(timeout=POLL_SECONDS if self.turn or self.pending else None)
                except Empty:
                    pass
                else:
                    if item is None:
                        return
                    self.pending.append(item)
                try:
                    self.tick()
                except Exception as exc:
                    logging.exception("Vision GPU turn failed")
                    self.fail_active(exc)
        finally:
            self.fail_active(RuntimeError("The vision scheduler stopped."))
            for task in self.pending:
                task.result.set_exception(RuntimeError("The vision scheduler stopped."))

    def tick(self):
        states = self.manager_states() if self.turn else ()
        if self.cancel_for_game(states):
            self.fail_active(VisionGameInterrupted())
            return
        for task in list(self.active.values()):
            self.poll_task(task)
        waiting = game_blocked(states) or any(
            not state or state.get("object3d_waiters") or state.get("gpu_policy") != self.gpu_policy
            for state in states
        )
        if self.turn and not self.active and (waiting or not self.inference or
                                              self.process.poll() is not None or
                                              time.monotonic() >= self.idle_until):
            self.release()
        if not self.pending:
            return
        task = self.pending[0]
        if self.active and (waiting or not self.parallel_vision or task.exclusive or
                            self.exclusive_lane or task.lane in self.active):
            return
        self.pending.popleft()
        self.active[task.lane] = task
        if task.exclusive or (self.exclusive_lane and self.exclusive_lane != task.lane):
            self.release()
        if not self.parallel_vision and task.lane == "sam2" and self.turn:
            self.release()
        if not self.turn:
            self.reserve_turn()
            self.gpu_lease = WindowsGpuLease(self.probe, self.gateway_port, self.peers)
            self.exclusive_lane = task.lane if task.exclusive else None
        self.launch(task)

    def worker_arguments(self, lane):
        budget = BUDGET_MIB[lane] if self.parallel_vision and not self.exclusive_lane else 0
        self.vision_jobs[lane] = job = VisionJob()
        return ["--vision-job", job.name, "--gpu-budget-mib", str(budget)]

    def worker_command(self, session):
        return super().worker_command(session) + self.worker_arguments("sam3d")

    def launch(self, task):
        if task.lane == "sam3d":
            if not self.process:
                self.start_worker()
            task.on_running()
            task.process = self.process
            task.process.stdin.write(json.dumps(str(task.path)) + "\n")
            task.process.stdin.flush()
        else:
            log_path = self.log_path("sam2")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("ab") as log:
                task.process = subprocess.Popen(
                    [*self.segmentation_command(task.path), *self.worker_arguments("sam2")],
                    stdout=log, stderr=log, env=self.worker_environment("sam2"),
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
        task.deadline = time.monotonic() + WAIT_SECONDS

    def poll_task(self, task):
        code = task.process.poll()
        if task.report.is_file() and (task.lane == "sam3d" or code == 0):
            result = json.loads(task.report.read_text(encoding="utf-8"))
            task.report.unlink()
            self.active.pop(task.lane)
            if task.lane == "sam2":
                self.vision_jobs.pop("sam2").close()
            if result.get("out_of_memory") and self.parallel_vision and not task.exclusive:
                task.exclusive = True
                self.pending.appendleft(task)
                return
            if "error" in result:
                task.result.set_exception(RuntimeError(result["error"]))
                return
            if task.lane == "sam3d":
                for path in task.inputs:
                    path.unlink(missing_ok=True)
                self.inference = True
                self.idle_until = time.monotonic() + self.policy_seconds("vision_idle_ms", WARM_SECONDS)
            task.result.set_result(result)
        elif code is not None and task.lane == "sam2":
            self.active.pop("sam2")
            self.vision_jobs.pop("sam2").close()
            task.result.set_exception(RuntimeError("The SAM 2 worker exited. Read its worker log."))
        elif code is not None or time.monotonic() >= task.deadline:
            raise RuntimeError(f"The {task.lane} worker exited or timed out. Read its worker log.")

    def fail_active(self, error):
        tasks = list(self.active.values())
        self.active.clear()
        if isinstance(error, VisionGameInterrupted):
            for process in {self.process, *(task.process for task in tasks)} - {None}:
                if process.poll() is None:
                    process.kill()
        self.release(tasks)
        for task in tasks:
            task.result.set_exception(error)

    def release(self, tasks=()):
        # Close the process group before either handoff mutex.
        for job in self.vision_jobs.values():
            job.close()
        self.vision_jobs.clear()
        for task in tasks:
            if task.process is not None and task.process is not self.process:
                try:
                    task.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    task.process.kill()
                    task.process.wait()
        self.exclusive_lane = None
        try:
            super().release()
        finally:
            if self.gpu_lease:
                self.gpu_lease.release()
                self.gpu_lease = None

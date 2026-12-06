"""Schedule native GPU turns and supervise the process that owns the model."""

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from .native_gpu_lease import (PEERS, VisionGameInterrupted, WindowsMutex, check_managers,
                               game_blocked, shared_policy)


WAIT_SECONDS = 600
POLL_SECONDS = 0.25
WARM_SECONDS = 10 * 60
REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class VisionPaths:
    sam3d_source: Path | None
    pipeline: Path
    torch_home: Path
    runtime: Path
    sam2_source: Path | None = None
    sam2_checkpoint: Path | None = None


class NativeWorkers:
    def __init__(self, gateway_port, storage, probe, *, paths=None, peers=PEERS):
        self.gateway_port = gateway_port
        self.storage = storage
        self.probe = probe
        self.paths = paths
        self.peers = peers
        self.gpu_policy = None
        self.gpu = None
        self.inference = None
        self.turn = None
        self.process = None
        self.session = None
        self.work = Queue()
        self.thread = threading.Thread(target=self.schedule, name="object3d-handoff")
        self.thread.start()

    def close(self):
        self.work.put(None)
        self.thread.join()

    def manager_states(self):
        return [self.probe(port, "/manager/status") for _, port in self.peers]

    def policy_seconds(self, key, fallback):
        return self.gpu_policy[key] / 1000 if self.gpu_policy else fallback

    def cancel_for_game(self, states):
        return self.gpu_policy and self.gpu_policy["vision_on_game"] == "cancel" and game_blocked(states)

    def reserve_turn(self):
        states = self.manager_states()
        self.gpu_policy = shared_policy(states)
        deadline = time.monotonic() + self.policy_seconds("handoff_timeout_ms", WAIT_SECONDS)
        while True:
            reason = self.request_turn(states)
            if reason is None:
                return
            self.pause_until(deadline, reason)
            states = self.manager_states()

    def request_turn(self, states):
        if any(state.get("object3d_gateway_port") != self.gateway_port for state in states):
            raise RuntimeError("Both text managers must have automatic Object3D enabled.")
        if any((state.get("memory_policy") or {}).get("profile") == "object3d" for state in states):
            raise RuntimeError("Return from the manual Object3D profile before using automatic handoff.")
        if shared_policy(states) != self.gpu_policy:
            raise RuntimeError("The GPU priority policy changed. Resubmit the vision job.")
        if game_blocked(states):
            if self.turn:
                self.release()
            return "The game or its cooldown is holding GPU priority."
        if not self.turn:
            if any(state.get("object3d_waiters") for state in states):
                return "Text requests did not finish taking their turn."
            turn = WindowsMutex(fr"Global\LightVisionTurn-{self.gateway_port}")
            if not turn.acquire():
                turn.close()
                raise RuntimeError("Another gateway already holds the Object3D turn.")
            self.turn = turn
        try:
            check_managers(self.probe, self.gateway_port, self.peers)
        except RuntimeError as exc:
            return str(exc)
        return None

    def start_worker(self):
        self.session = tempfile.TemporaryDirectory(prefix="worker-", dir=self.storage)
        log_path = self.log_path("sam3d")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as log:
            self.process = subprocess.Popen(
                self.worker_command(Path(self.session.name)), stdin=subprocess.PIPE,
                stdout=log, stderr=log, text=True, encoding="utf-8",
                env=self.worker_environment("sam3d"),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        ready = self.receive(Path(self.session.name) / "ready.json", 90)
        if "error" in ready:
            raise RuntimeError(ready["error"])
        self.gpu = ready["gpu"]

    def log_path(self, worker):
        runtime = self.paths.runtime if self.paths else self.storage
        return runtime / "logs" / f"{worker}-worker.log"

    def worker_environment(self, worker):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        if self.paths:
            env["TORCH_HOME"] = str(self.paths.torch_home)
            env["MPLCONFIGDIR"] = str(self.paths.runtime / "matplotlib-cache")
            miopen = self.paths.runtime / "miopen" / worker
            for variable, name in (("MIOPEN_USER_DB_PATH", "db"), ("MIOPEN_CUSTOM_CACHE_DIR", "cache")):
                directory = miopen / name
                directory.mkdir(parents=True, exist_ok=True)
                env[variable] = str(directory)
        return env

    def peer_arguments(self):
        return [part for name, port in self.peers for part in (f"--{name}-port", str(port))]

    def check_sam2(self):
        if not self.paths or not self.paths.sam2_source or not self.paths.sam2_checkpoint:
            raise RuntimeError("Configure the SAM 2 source and checkpoint.")
        if not (self.paths.sam2_source / "sam2").is_dir() or not self.paths.sam2_checkpoint.is_file():
            raise RuntimeError("Install the pinned SAM 2 source and checkpoint.")

    def segmentation_command(self, spec):
        return [sys.executable, "-u", str(REPO / "sam2/R9700/sam2_segment.py"),
                "--gateway-port", str(self.gateway_port), "--job", str(spec),
                "--source", str(self.paths.sam2_source), "--checkpoint", str(self.paths.sam2_checkpoint),
                *self.peer_arguments()]

    def worker_command(self, session):
        return [sys.executable, "-u", "-m", "sam3d.R9700.native_worker", str(self.gateway_port),
                str(self.paths.sam3d_source), str(self.paths.pipeline), str(session), *self.peer_arguments()]

    @staticmethod
    def stage_inputs(inputs, folder):
        paths = []
        for name, data in zip(("image", "mask", "pointmap"), inputs, strict=True):
            if data is not None:
                path = folder / f"{name}.npy"
                np.save(path, data, allow_pickle=False)
                paths.append(path)
        return paths

    def receive(self, path, timeout):
        deadline = time.monotonic() + timeout
        while not path.is_file():
            if self.cancel_for_game(self.manager_states()):
                raise VisionGameInterrupted()
            if self.process.poll() is not None:
                raise RuntimeError("The native worker exited. Read the Object3D worker log.")
            self.pause_until(deadline, "The native worker timed out.")
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def pause_until(deadline, message):
        if time.monotonic() >= deadline:
            raise RuntimeError(message)
        time.sleep(POLL_SECONDS)

    def release(self):
        if self.process:
            try:
                self.process.stdin.close()
            except OSError:
                pass
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
        if self.turn:
            self.turn.release()
            self.turn.close()
            self.turn = None
        if self.session:
            try:
                self.session.cleanup()
            except OSError:
                logging.exception("Could not remove the native worker's temporary files")
            self.session = None
        self.inference = None

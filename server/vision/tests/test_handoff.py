"""Exercise automatic GPU turns through two real managers and CPU fixtures."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from server.vision.object3d_http_server import SAM2_SEGMENT, NativeGateway, probe
from server.vision.vision_handoff import VisionHandoff
from server.vision.windows_vision_job import join_vision_job
from sam3d.R9700.sam3d_engine import read_input
from server.vision.tests.test_object3d import multipart, png, request, serving

ROOT = Path(__file__).resolve().parents[3]
LIGHT, D1, GATEWAY = 8186, 8196, 8197
PORTS = {8081: LIGHT, 8091: D1}
DECISION = {"state": "Sample", "questions": {"ok": {"type": "noul", "instructions": "Is it OK?"}}}


def call(port, endpoint, payload):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=45)
    try:
        connection.request("POST", endpoint, json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def wait_for(predicate, description, timeout=25):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.1)
    raise AssertionError(description)


def fixture_probe(port, path):
    return probe(PORTS[port], path)


def fixture_worker(session, release, job):
    join_vision_job(job)
    gpu = {"name": "CPU fixture", "total_vram_bytes": 0}
    (session / "ready.json").write_text(json.dumps({"gpu": gpu}))
    for line in sys.stdin:
        folder = Path(json.loads(line))
        wait_for(release.is_file, "release from test")
        (folder / "object.ply").write_bytes(b"fake-ply")
        (folder / "transform.json").write_text("{}")
        result = {"model_load_ms": 0, "inference_ms": 1, "gpu": gpu}
        temporary = folder / "reply.tmp"
        temporary.write_text(json.dumps(result))
        temporary.replace(folder / "result.json")


def fixture_segment(spec, release, job):
    join_vision_job(job)
    wait_for(release.is_file, "release from test")
    spec.with_suffix(".result.json").write_text(json.dumps({"frames": []}))


class FixtureHandoff(VisionHandoff):
    def check_sam2(self):
        pass

    def segmentation_command(self, spec):
        return [sys.executable, __file__, "segment", str(spec), str(self.storage / "release")]

    def worker_command(self, session):
        return [sys.executable, __file__, "worker", str(session), str(self.storage / "release"),
                self.worker_arguments("sam3d")[1]]


@unittest.skipUnless(os.name == "nt" and os.environ.get("LIGHT_TEST_MANAGER"),
                     "Requires compiled Windows manager candidate")
class HandoffTest(unittest.TestCase):
    def test_waits_in_both_directions_and_releases_worker(self):
        self.run_scenario("cancel")

    def test_can_finish_active_vision_for_a_game(self):
        self.run_scenario("finish_active")

    def run_scenario(self, game_action):
        binary = Path(os.environ["LIGHT_TEST_MANAGER"]).resolve()
        game = binary.with_name("manager_fake_game.exe")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            policy = root / "policy.json"
            policy.write_text(json.dumps({"profile": "shared", "max_context_tokens": 81920,
                                         "min_context_tokens": 2048, "headroom_mib": 1024,
                                         "d1_reserve_mib": 8192, "revision": 1}))
            priority = json.loads((ROOT / "server/gpu-policy.json").read_text())
            priority.update(vision_on_game=game_action, game_exit_delay_ms=1500, chat_idle_ms=90000, text_drain_quiet_ms=150,
                            handoff_timeout_ms=20000)
            priority_path = root / "gpu-policy.json"
            priority_path.write_text(json.dumps(priority))
            processes = []
            try:
                for kind, port, backend, peer in (("light", LIGHT, 8187, D1),
                                                   ("d1", D1, 8198, LIGHT)):
                    home = root / kind
                    home.mkdir()
                    config = home / "manager.json"
                    config.write_text(json.dumps({
                        "service_kind": kind, "host": "127.0.0.1", "port": port,
                        "upstream_port": backend, "test_mode": True,
                        "engine": sys.executable, "idle_ms": 120000,
                        "engine_arguments": [str(ROOT / "server/tests/manager_fake_engine.py"),
                                             "--port", str(backend)],
                        "memory_policy_file": str(policy), "memory_peer_port": peer,
                        "gpu_policy_file": str(priority_path),
                        "object3d_gateway_port": GATEWAY,
                        "game_executables": [str(game)],
                    }))
                    processes.append(subprocess.Popen(
                        [str(binary), "--config", str(config)],
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    ))
                if game_action == "cancel":
                    self.exercise(root)
                self.exercise_games(root / "games", game, game_action)
            finally:
                for port in PORTS.values():
                    try:
                        call(port, "/shutdown", {})
                    except OSError:
                        pass
                for process in processes:
                    try:
                        process.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

    def exercise(self, root):
        def state(port):
            return probe(port, "/manager/status")

        wait_for(lambda: all(state(p).get("object3d_gateway_port") == GATEWAY for p in PORTS.values()),
                 "both managers started")
        self.assertEqual(state(LIGHT)["config_reload"]["idle_ms"], 90000)
        self.assertEqual(state(LIGHT)["gpu_policy"], state(D1)["gpu_policy"])
        self.assertEqual(call(LIGHT, "/v1/generate", {})[0], 503)
        wait_for(lambda: state(LIGHT).get("reason") == "engine_ready", "Light ready")
        light_generation = state(LIGHT)["generation"]
        endpoint = "/v1/chat/completions"
        engine = FixtureHandoff(GATEWAY, root, fixture_probe, parallel=True)
        gateway = NativeGateway(engine, read_input, None, root, time.monotonic(), queued=True)
        release = root / "release"
        try:
            with serving(gateway) as gateway_port, ThreadPoolExecutor() as pool:
                try:
                    stream = pool.submit(call, LIGHT, endpoint, {"stream": True, "delay": 0.5, "chunks": 6})
                    wait_for(lambda: state(LIGHT).get("active_requests", 0) > 0, "text stream active")
                    self.assertEqual(call(LIGHT, "/v1/generate", {"async": True, "delay": 7})[0], 202)
                    fields = {"image": png("RGB", (20, 30, 40)), "mask": png("L", 255)}
                    status, job, _ = request(gateway_port, "/v1/objects", multipart(fields))
                    self.assertEqual((status, job["status"]), (202, "queued"))
                    self.assertEqual(request(gateway_port, job["status_url"])[1]["status"], "queued")
                    self.assertIn(b"data: [DONE]", stream.result(12)[1])
                    self.assertEqual(request(gateway_port, job["status_url"])[1]["status"], "queued",
                                     "the backend async job must still own the GPU")
                    wait_for(lambda: request(gateway_port, job["status_url"])[1]["status"] == "running",
                             "3D starts after the text drain")
                    self.assertTrue(all(state(p).get("engine_running") is False for p in PORTS.values()))
                    text = {"prompt": "Wait for Object3D", "max_tokens": 4}
                    completion = pool.submit(call, LIGHT, endpoint, text)
                    decision = pool.submit(call, D1, "/v1/decide", DECISION)
                    wait_for(lambda: all(state(p).get("object3d_waiters") == 1 for p in PORTS.values()),
                             "both requests have entered their wait queues")
                    self.assertFalse(completion.done() or decision.done())
                    release.touch()
                    for submitted, response in ((text, completion), (DECISION, decision)):
                        status, body = response.result(30)
                        self.assertEqual(status, 200, body)
                        self.assertEqual(json.loads(body)["sha256"],
                                         hashlib.sha256(json.dumps(submitted).encode()).hexdigest())
                    _, result, _ = request(gateway_port, job["status_url"])
                    self.assertEqual(result["status"], "succeeded")
                    self.assertEqual(request(gateway_port, result["artifacts"]["object.ply"])[1], b"fake-ply")
                    self.assertFalse(any(state(p)["object3d_handoff"] for p in PORTS.values()))
                    self.assertEqual(state(LIGHT)["generation"], light_generation + 1,
                                     "Light should load the shared allocation once")
                finally:
                    release.touch()
        finally:
            engine.close()

    def exercise_games(self, root, game, game_action):
        root.mkdir()
        release = root / "release"
        engine = FixtureHandoff(GATEWAY, root, fixture_probe, parallel=game_action == "cancel")
        gateway = NativeGateway(engine, read_input, None, root, time.monotonic(), queued=True,
                                segmentation_root=root)
        try:
            with serving(gateway) as port, ThreadPoolExecutor() as pool:
                fields = {"image": png("RGB", (20, 30, 40)), "mask": png("L", 255)}

                def submit():
                    code, job, _ = request(port, "/v1/objects", multipart(fields))
                    self.assertEqual(code, 202)
                    return job["status_url"]

                def status(url):
                    return request(port, url)[1]["status"]

                first = submit()
                wait_for(lambda: status(first) == "running", "first vision job started")
                self.assertEqual(request(port, "/manager/status")[1]["gpu_policy"]["vision_on_game"], game_action)
                if game_action == "cancel":
                    image = root / "image.png"
                    image.write_bytes(fields["image"])
                    body = json.dumps({"frames": [str(image)], "output_dir": str(root / "masks")})
                    segmentation = pool.submit(request, port, SAM2_SEGMENT, body, {"Content-Type": "application/json"})
                    wait_for(lambda: all(engine.active_lanes().values()), "both vision lanes started")
                process = subprocess.Popen([str(game)], creationflags=subprocess.CREATE_NO_WINDOW)
                try:
                    wait_for(lambda: all(fixture_probe(p, "/manager/status").get("games") for p in PORTS),
                             "both managers detected the game")
                    if game_action == "cancel":
                        wait_for(lambda: status(first) == "failed" and engine.process is None,
                                 "game priority stopped the active vision job and released its worker")
                        self.assertEqual(request(port, first)[1]["error"]["code"], "gaming_active")
                        code, body, _ = segmentation.result(5)
                        self.assertEqual((code, body["error"]["code"]), (503, "gaming_active"))
                    else:
                        self.assertEqual(status(first), "running")
                        release.touch()
                        wait_for(lambda: status(first) == "succeeded" and engine.process is None,
                                 "vision finished and released the worker while the game was open")
                    second = submit()
                    self.assertEqual(status(second), "queued")
                    self.assertIsNone(engine.process)
                finally:
                    process.terminate()
                    process.wait(timeout=5)
                wait_for(lambda: fixture_probe(8081, "/manager/status").get("reason") == "game_exit_cooldown",
                         "the game exit cooldown started")
                self.assertEqual(status(second), "queued")
                release.touch()
                wait_for(lambda: status(second) == "succeeded", "vision resumed after the game cooldown")
                self.assertIsNotNone(engine.process, "SAM 3D should stay warm without text demand")
                code, body = call(LIGHT, "/v1/chat/completions", {"prompt": "Take the GPU turn", "max_tokens": 4})
                self.assertEqual(code, 200, body)
                self.assertIsNone(engine.process, "the warm SAM 3D worker should yield to text")
        finally:
            release.touch()
            engine.close()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        fixture_worker(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) > 1 and sys.argv[1] == "segment":
        fixture_segment(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[5])
    else:
        unittest.main()

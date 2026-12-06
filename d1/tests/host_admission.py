"""Check d1 GPU deferral and shared Inkling release on isolated Windows loopback ports."""
import argparse
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "server/tests"
POLICY = {"profile": "shared", "max_context_tokens": 200704, "min_context_tokens": 2048,
          "headroom_mib": 1024, "revision": 1, "d1_reserve_mib": 7168}
HIGH_FLOOR_MIB = 1048576


def call(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = Request(f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=2) as response:
        return json.load(response)


def wait(check):
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        try:
            if result := check():
                return result
        except OSError:
            pass
        time.sleep(0.1)
    raise TimeoutError("The test manager did not reach the expected state")


@contextmanager
def manager(binary, directory, config):
    path = directory / "manager.json"
    (directory / "policy.json").write_text(json.dumps(POLICY))
    config.update(host="127.0.0.1", test_mode=True, engine=sys.executable, engine_arguments=[],
                  memory_policy_file=str(directory / "policy.json"), memory_peer_port=18283)
    path.write_text(json.dumps(config))
    proc = subprocess.Popen([str(binary), "--config", str(path)], cwd=directory,
                            env={**os.environ, "PYTHONPATH": str(FIXTURES)}, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        wait(lambda: call(config["port"], "/manager/status"))
        yield
    finally:
        try:
            call(config["port"], "/shutdown", {})
        finally:
            proc.wait(timeout=15)


def check_d1(binary, folder):
    primary = folder / "cpu"
    primary.mkdir()
    (primary / "manager.json").write_text(json.dumps({"host": "127.0.0.1", "service_kind": "d1", "test_mode": True,
        "upstream_port": 18194, "cpu_decision_queue": True, "engine": sys.executable,
        "engine_arguments": [str(FIXTURES / "manager_fake_engine.py"), "--port", "18194", "--gpu-demand"]}))
    config = {"port": 18191, "upstream_port": 18192, "service_kind": "d1", "cpu_manager_config": "cpu/manager.json",
              "gpu_host_start_free_mib": HIGH_FLOOR_MIB}
    query = {"state": "Route", "questions": {"q": {"type": "noul", "instructions": "Route?"}}}
    with manager(binary, folder, config):
        wait(lambda: call(18191, "/manager/memory")["gpu_host_blocked"])
        wait(lambda: call(18191, "/v1/decide", query))
        wait(lambda: call(18191, "/manager/status")["reason"] == "insufficient_host_memory")
        status = call(18191, "/manager/status")
        assert status["cpu"]["engine_ready"] and status["generation"] == 0
        assert not call(18191, "/manager/memory")["gpu_accepting"]


def check_light(binary, folder, peer):
    config = {"port": 18281, "upstream_port": 18282, "inkling_engine": sys.executable,
              "inkling_model": "manager_fake_engine", "inkling_runtime_bin": str(Path(sys.executable).parent),
              "shared_host_drain_mib": HIGH_FLOOR_MIB, "shared_host_working_set_mib": 1024}
    with manager(binary, folder, config):
        wait(lambda: call(18281, "/v1/chat/completions", {"model": "Inkling-2-Mini", "messages": []}))
        ready = call(18281, "/manager/status")
        peer["cpu_engine_running"] = True
        wait(lambda: call(18281, "/manager/status")["last_stop_reason"] == "host_memory_drain")
        wait(lambda: call(18281, "/manager/status")["state"] == "unloaded")
        assert ready["generation"] == call(18281, "/manager/status")["generation"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manager", type=Path, default=ROOT / "build/server/bin/light_manager.exe")
    binary = parser.parse_args().manager.resolve()
    peer = {"enabled": True, "engine_running": False, "cpu_engine_running": False, "applied": POLICY}

    class Peer(BaseHTTPRequestHandler):
        def do_GET(self):
            data = json.dumps(peer).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 18283), Peer) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            with TemporaryDirectory() as d1_folder, TemporaryDirectory() as light_folder:
                check_d1(binary, Path(d1_folder))
                check_light(binary, Path(light_folder), peer)
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()

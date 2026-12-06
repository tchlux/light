"""Verify the public manager routes against private loopback fixtures."""

from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest


JOB = "/v1/objects/" + "a" * 32


class Service(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body, content_type="application/json", **headers):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == JOB + "/object.ply":
            self.reply(200, b"ply\x00data", "application/octet-stream", Content_Disposition='attachment; filename="object.ply"')
        else:
            self.reply(200, {"service": self.server.kind, "path": self.path})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path == "/v1/objects":
            self.reply(202, {"status_url": JOB, "upload": body.decode()}, Location=JOB, Retry_After="1")
        elif not body:
            self.reply(503, {"error": {"code": "engine_loading"}}, Retry_After="5")
        else:
            self.reply(200, {"service": self.server.kind, "request": json.loads(body)})


@contextmanager
def service(kind):
    with ThreadingHTTPServer(("127.0.0.1", 0), Service) as server:
        server.kind = kind
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def request(port, method, path, body=None, content_type="application/json"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
    try:
        conn.request(method, path, body, {"Content-Type": content_type})
        response = conn.getresponse()
        return response.status, response.headers, response.read()
    finally:
        conn.close()


@unittest.skipUnless(os.name == "nt" and os.environ.get("LIGHT_TEST_MANAGER"), "Requires compiled Windows manager")
class PublicRoutes(unittest.TestCase):
    def test_routes_share_one_listener(self):
        with service("decision") as decision, service("vision") as vision, TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = Path(__file__).resolve().parents[2] / "docs"
            with socket.socket() as port_socket:
                port_socket.bind(("127.0.0.1", 0))
                port = port_socket.getsockname()[1]
            config = root / "manager.json"
            config.write_text(json.dumps({"port": port, "decision_api_port": decision, "object3d_gateway_port": vision,
                                          "test_mode": True, "docs_directory": str(docs),
                                          "docs_file": str(docs / "SERVER.md")}))
            manager = subprocess.Popen([os.environ["LIGHT_TEST_MANAGER"], "--config", str(config)],
                                       creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                deadline = time.monotonic() + 8
                while True:
                    try:
                        request(port, "GET", "/manager/status")
                        break
                    except OSError:
                        if manager.poll() is not None or time.monotonic() >= deadline:
                            raise
                        time.sleep(0.1)
                self.exercise(port)
            finally:
                if manager.poll() is None:
                    manager.terminate()
                manager.wait(timeout=5)

    def exercise(self, port):
        code, _, body = request(port, "POST", "/v1/decide", '{"state":"example"}')
        self.assertEqual((code, json.loads(body)), (200, {"service": "decision", "request": {"state": "example"}}))
        code, headers, body = request(port, "POST", "/v1/decide", "")
        self.assertEqual((code, headers["Retry-After"], json.loads(body)["error"]["code"]), (503, "5", "engine_loading"))
        upload = '--test\r\nContent-Disposition: form-data; name="image"\r\n\r\nupload data\r\n--test--\r\n'
        code, headers, body = request(port, "POST", "/v1/objects", upload, "multipart/form-data; boundary=test")
        self.assertEqual((code, headers["Location"], headers["Retry-After"]), (202, JOB, "1"))
        self.assertEqual(json.loads(body)["upload"], upload)
        code, headers, body = request(port, "GET", JOB + "/object.ply")
        self.assertEqual((code, headers["Content-Type"], body), (200, "application/octet-stream", b"ply\x00data"))
        self.assertIn("object.ply", headers["Content-Disposition"])
        code, _, body = request(port, "POST", "/internal/sam2/segment", '{"frames":[]}')
        self.assertEqual((code, json.loads(body)["service"]), (200, "vision"))
        for route, kind, target in (("/health/decide", "decision", "/health"),
                                    ("/manager/status/vision", "vision", "/manager/status")):
            code, _, body = request(port, "GET", route)
            self.assertEqual((code, json.loads(body)), (200, {"service": kind, "path": target}))
        code, _, body = request(port, "GET", "/docs/ARCHITECTURE.md")
        self.assertEqual(code, 200)
        self.assertIn(b"# Architecture", body)
        self.assertEqual(request(port, "GET", "/v1/objects/not-a-job")[0], 404)


if __name__ == "__main__":
    unittest.main()

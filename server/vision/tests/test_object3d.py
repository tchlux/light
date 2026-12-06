"""Exercise the LAN API and pose contract without loading SAM 3D weights."""

from contextlib import contextmanager
import http.client
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

from server.vision.object3d_http_server import Gateway, JOBS, NativeGateway, SAM2_SEGMENT, Server, Worker
from sam3d.R9700.sam3d_engine import export_transform, read_input


BOUNDARY = "light-vision-integration-test"
UPLOAD = {"Content-Type": f"multipart/form-data; boundary={BOUNDARY}"}


def multipart(fields):
    parts = []
    for name, value in fields.items():
        parts.extend([f"--{BOUNDARY}\r\nContent-Disposition: form-data; "
                      f'name="{name}"; filename="{name}"\r\n\r\n'.encode(), value, b"\r\n"])
    return b"".join([*parts, f"--{BOUNDARY}--\r\n".encode()])


def png(mode, value):
    output = BytesIO()
    Image.new(mode, (2, 2), value).save(output, "PNG")
    return output.getvalue()


@contextmanager
def serving(backend):
    with Server(("127.0.0.1", 0), backend, None) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def request(port, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        if headers is None:
            headers = UPLOAD if body is not None else {}
        connection.request("GET" if body is None else "POST", path, body, headers)
        response = connection.getresponse()
        data = response.read()
        if response.getheader("Content-Type") == "application/json":
            data = json.loads(data)
        return response.status, data, response.headers
    finally:
        connection.close()


class FixtureEngine:
    """Create a tiny artifact through the same job lifecycle as the GPU engine."""

    gpu = {"name": "test fixture", "total_vram_bytes": 0}
    inference = None

    def __init__(self):
        self.finish_job = threading.Event()
        self.calls = 0

    def run(self, inputs, folder):
        image, mask, points = inputs
        assert image.shape[:2] == mask.shape and mask.any()
        if not self.finish_job.wait(10):
            raise TimeoutError("The fixture was not released")
        self.calls += 1
        self.inference = self
        names = ("x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 "
                 "scale_2 rot_0 rot_1 rot_2 rot_3")
        vertices = np.zeros(1, dtype=[(name, "f4") for name in names.split()])
        vertices["rot_0"] = 1
        PlyData([PlyElement.describe(vertices, "vertex")]).write(str(folder / "object.ply"))
        (folder / "transform.json").write_text(
            json.dumps(export_transform(np.eye(4), points is not None)), encoding="utf-8"
        )
        return {"model_load_ms": int(self.calls == 1), "inference_ms": 1, "gpu": self.gpu}


class Object3DTest(unittest.TestCase):
    def test_segmentation_paths_stay_under_configured_root(self):
        class Segmenter:
            def segment(self, frames, output, point):
                self.call = (frames, output, point)
                output.mkdir()
                return {"frames": [{"index": 0}]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "vision"
            root.mkdir()
            image = root / "image.png"
            image.write_bytes(png("RGB", (20, 30, 40)))
            outside = root.parent / "outside.png"
            outside.write_bytes(image.read_bytes())
            output = root / "masks"
            engine = Segmenter()
            gateway = NativeGateway(engine, read_input, None, root, time.monotonic(),
                                    segmentation_root=root, reconstruction_enabled=False)
            with serving(gateway) as port:
                def submit(frame, target):
                    body = json.dumps({"frames": [str(frame)], "output_dir": str(target), "point": [0, 1]})
                    return request(port, SAM2_SEGMENT, body, {"Content-Type": "application/json"})

                self.assertEqual(submit(outside, output)[0], 400)
                self.assertEqual(submit(image, root.parent / "outside")[0], 400)
                self.assertEqual(submit(image, output)[:2], (200, {"frames": [{"index": 0}]}))
                self.assertEqual(engine.call, ([image], output, [0, 1]))
                self.assertEqual(submit(image, output)[0], 409)
                self.assertEqual(request(port, JOBS, multipart({"image": image.read_bytes()}))[0], 503)

    def test_pose_matches_upstream_row_vector_order(self):
        native = np.array([[0, -2, 0, 0], [3, 0, 0, 0], [0, 0, 4, 0], [1, 2, 3, 1]])
        pose = export_transform(native, True)
        expected = [-7, 0, 15, 1]
        np.testing.assert_allclose(np.asarray(pose["object_to_camera"]) @ [1, 2, 3, 1], expected)
        self.assertEqual(pose["camera_units"], "meters")

    def test_lidar_validation_and_camera_axes(self):
        fields = {"image": png("RGB", (20, 30, 40)), "mask": png("L", 255)}
        pointmap = np.tile(np.array([0.1, 0.2, 1], dtype="<f4"), (2, 2, 1))
        pointmap[1, 1] = np.nan
        _, _, points = read_input({**fields, "pointmap": pointmap.tobytes()})
        np.testing.assert_allclose(points[0, 0], [-0.1, -0.2, 1])
        self.assertTrue(np.isnan(points[1, 1]).all())
        with self.assertRaisesRegex(ValueError, "positive|Z > 0"):
            read_input({**fields, "pointmap": (-pointmap).tobytes()})
        with self.assertRaisesRegex(ValueError, "foreground"):
            read_input({**fields, "mask": png("L", 0)})

    def test_setup_error_keeps_status_available(self):
        worker = Worker(None, None, "Missing checkpoints", Path("."), time.monotonic())
        with serving(worker) as worker_port, serving(Gateway(worker_port)) as gateway:
            status, health, _ = request(gateway, "/health")
            self.assertEqual(status, 503)
            self.assertEqual(health["error"]["message"], "Missing checkpoints")
            status, report, _ = request(gateway, "/manager/status")
            self.assertEqual(status, 200)
            self.assertEqual(report["resource_policy"], "separate_gpu_host")
            self.assertEqual({peer["port"] for peer in report["peers"].values()}, {8081, 8091})

    def test_submission_busy_download_and_warm_reuse(self):
        fields = {"image": png("RGB", (20, 30, 40)), "mask": png("L", 255)}
        engine = FixtureEngine()
        with tempfile.TemporaryDirectory() as directory:
            worker = Worker(engine, read_input, None, Path(directory), time.monotonic())
            with serving(worker) as worker_port, serving(Gateway(worker_port)) as gateway:
                self.assertEqual(request(gateway, JOBS, multipart({"mask": fields["mask"]}))[0], 400)
                self.assertFalse(request(gateway, "/health")[1]["model_loaded"])
                try:
                    status, job, headers = request(gateway, JOBS, multipart(fields))
                    self.assertEqual(status, 202, job)
                    path = headers["Location"]
                    self.assertEqual(job["status_url"], path)
                    self.assertEqual(request(gateway, f"{path}/object.ply")[0], 409)
                    status, error, headers = request(gateway, JOBS, multipart(fields))
                    self.assertEqual((status, error["error"]["code"], headers["Retry-After"]),
                                     (429, "manager_busy", "5"))
                finally:
                    engine.finish_job.set()
                worker.thread.join(10)
                _, job, _ = request(gateway, path)
                self.assertEqual(job["status"], "succeeded")
                self.assertEqual(job["timing_ms"]["model_load"], 1)
                _, artifact, _ = request(gateway, job["artifacts"]["object.ply"])
                self.assertEqual(PlyData.read(BytesIO(artifact))["vertex"].count, 1)
                _, transform, _ = request(gateway, job["artifacts"]["transform.json"])
                self.assertEqual(transform["camera_units"], "model_estimated")
                _, second, _ = request(gateway, JOBS, multipart(fields))
                worker.thread.join(10)
                _, second, _ = request(gateway, second["status_url"])
                self.assertEqual(second["timing_ms"]["model_load"], 0)
                self.assertEqual(engine.calls, 2)


if __name__ == "__main__":
    unittest.main()

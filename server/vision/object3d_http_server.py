#!/usr/bin/env python3
"""Vision gateway and SAM 3D worker HTTP service."""

import argparse
from collections import OrderedDict
from contextlib import nullcontext
from email import policy
from email.parser import BytesParser
import http.client
import http.server
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from uuid import uuid4

from .native_gpu_lease import PEERS, VisionGameInterrupted, add_peer_arguments, game_blocked, peer_ports, shared_policy


DOCS = Path(__file__).resolve().parents[2] / "docs/VISION.md"
JOBS = "/v1/objects"
SAM2_SEGMENT = "/internal/sam2/segment"
JOB_ROUTE = re.compile(r"/v1/objects/([0-9a-f]{32})(?:/(object\.ply|transform\.json))?")
ARTIFACT_TYPES = {"object.ply": "application/octet-stream", "transform.json": "application/json"}
MODEL = "facebook/sam-3d-objects"
MAX_UPLOAD = 64 * 1024 * 1024
MAX_RESULTS = 16
RESULT_TTL = 3600


class ApiError(Exception):
    def __init__(self, status, code, message, retry_after=None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.retry_after = retry_after


def busy():
    return ApiError(429, "manager_busy", "A 3D submission or job is in progress. Retry later.", 5)


def bad_upload(message):
    return ApiError(400, "invalid_request", message)


def multipart_fields(content_type, body):
    message = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body
    )
    if not message.is_multipart() or message.defects:
        raise bad_upload("Send image and mask as multipart/form-data.")
    fields = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="Content-Disposition")
        if (part.is_multipart() or part.defects or part.get_content_disposition() != "form-data"
                or name not in {"image", "mask", "pointmap"} or name in fields
                or part.get("Content-Transfer-Encoding") is not None):
            raise bad_upload("Send one image, one mask and at most one pointmap.")
        fields[name] = part.get_payload(decode=True)
    if not {"image", "mask"} <= fields.keys():
        raise bad_upload("Send both image and mask.")
    return fields


def probe(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        result = json.loads(response.read(64 * 1024))
        return result if response.status in (200, 503) and isinstance(result, dict) else {}
    except (OSError, http.client.HTTPException, ValueError):
        return {}
    finally:
        conn.close()


def text_peers(ports=PEERS, states=None):
    peers = {}
    if states is None:
        states = [probe(port, "/manager/status") for _, port in ports]
    for (name, port), peer in zip(ports, states, strict=True):
        peers[name] = {
            "port": port, "state": peer.get("state", "unavailable"),
            "active_requests": peer.get("active_requests"),
            "backend_active_requests": peer.get("backend_active_requests"),
            "waiting_requests": peer.get("object3d_waiters"),
            "game_priority_active": game_blocked((peer,)),
            "memory_profile": (peer.get("memory_policy") or {}).get("profile"),
        }
    return peers


class Gateway:
    def __init__(self, worker_port, native=False):
        self.worker_port = worker_port
        self.native = native
        self.submission = threading.Lock()

    def unavailable(self):
        setup = ("Ask the operator to start the Windows worker under the object3d memory profile."
                 if self.native else "Ask the operator to start the loopback connection to the vision worker.")
        return ApiError(
            503, "worker_unavailable",
            f"The SAM 3D GPU worker is offline. {setup} See GET /docs.", 5,
        )

    def status(self):
        worker = probe(self.worker_port, "/manager/status")
        if worker.get("service_kind") != "object3d_worker":
            worker = {}
        return {
            "service_kind": "object3d", "model": MODEL, "state": worker.get("state", "unavailable"),
            "ready": worker.get("ready", False), "active_requests": worker.get("active_requests", 0),
            "documentation_url": "/docs",
            "resource_policy": "object3d_profile" if self.native else "separate_gpu_host",
            "worker": worker or {"error": {"code": "worker_unavailable",
                                          "message": str(self.unavailable())}},
            "peers": text_peers(),
        }

    def handle(self, handler, path, match):
        if path == "/manager/status":
            handler.json(200, self.status())
        elif handler.command == "POST":
            if not self.submission.acquire(blocking=False):
                raise busy()
            try:
                worker = probe(self.worker_port, "/health")
                if worker.get("service_kind") != "object3d_worker":
                    raise self.unavailable()
                if not worker.get("ready"):
                    problem = worker.get("error", {})
                    raise ApiError(503, "worker_setup_required",
                                   problem.get("message", "Read GET /manager/status."))
                if worker.get("active_requests"):
                    raise busy()
                self.relay(handler, path, upload=True)
            finally:
                self.submission.release()
        else:
            self.relay(handler, path)

    def relay(self, handler, path, upload=False):
        conn = http.client.HTTPConnection("127.0.0.1", self.worker_port, timeout=20)
        try:
            try:
                conn.connect()
            except OSError as exc:
                raise self.unavailable() from exc
            kwargs = {}
            if upload:
                body = handler.read_upload()
                kwargs = {"body": body, "headers": {"Content-Type": handler.headers["Content-Type"]}}
            try:
                conn.request(handler.command, path, **kwargs)
                response = conn.getresponse()
                length = response.length
                if length is None or response.status not in {200, 202, 400, 404, 409, 411, 413, 415, 429, 503}:
                    raise http.client.HTTPException("Invalid worker response")
            except (OSError, http.client.HTTPException) as exc:
                message = ("The worker connection failed after submission. The job may have been accepted."
                           if upload else "The worker connection failed. Read GET /manager/status.")
                raise ApiError(503, "worker_connection_lost", message, None if upload else 5) from exc
            forwarded = {name: response.getheader(name) for name in
                         ("Location", "Retry-After", "Content-Disposition") if response.getheader(name)}
            handler.stream(response.status, response.getheader("Content-Type", "application/json"),
                           length, response, forwarded)
        finally:
            conn.close()


class Worker:
    def __init__(self, engine, read_input, startup_error, storage, started, *, queued=False):
        self.engine = engine
        self.read_input = read_input
        self.startup_error = startup_error
        self.storage = storage
        self.started = started
        self.queued = queued
        self.lock = threading.Lock()
        self.submission = threading.Lock()
        self.jobs = OrderedDict()
        self.active = None
        self.thread = None

    def status(self):
        with self.lock:
            ready = self.startup_error is None
            loaded = ready and self.engine.inference is not None
            state = "unavailable"
            if ready:
                state = "busy" if self.active else ("ready" if loaded else "unloaded")
            result = {
                "service_kind": "object3d_worker", "model": MODEL, "state": state,
                "ready": ready, "model_loaded": loaded, "active_requests": int(self.active is not None),
                "gpu": self.engine.gpu if ready else None, "documentation_url": "/docs",
            }
            if not ready:
                result["error"] = {"code": "worker_setup_required", "message": self.startup_error}
            return result

    def handle(self, handler, path, match):
        if path in {"/health", "/manager/status"}:
            status = self.status()
            handler.json(503 if path == "/health" and not status["ready"] else 200, status)
        elif handler.command == "POST":
            self.submit(handler)
        else:
            self.read_job(handler, *match.groups())

    def prune(self, make_space=False):
        now = time.monotonic()
        for job_id, (_, finished) in list(self.jobs.items()):
            if finished is None:
                continue
            if now - finished >= RESULT_TTL or (make_space and len(self.jobs) >= MAX_RESULTS):
                self.jobs.pop(job_id)
                shutil.rmtree(self.storage / job_id, ignore_errors=True)

    def submit(self, handler):
        if not self.submission.acquire(blocking=False):
            raise busy()
        try:
            with self.lock:
                if self.startup_error is not None:
                    raise ApiError(503, "worker_setup_required", self.startup_error)
                if self.active:
                    raise busy()
            body = handler.read_upload()
            fields = multipart_fields(handler.headers["Content-Type"], body)
            try:
                inputs = self.read_input(fields)
            except ValueError as exc:
                raise bad_upload(str(exc)) from exc
            job_id = uuid4().hex
            path = f"{JOBS}/{job_id}"
            job = {"id": job_id, "status": "queued" if self.queued else "running", "status_url": path}
            with self.lock:
                self.prune(make_space=True)
                self.jobs[job_id] = (job, None)
                self.active = job_id
                self.thread = threading.Thread(target=self.run, args=(job, inputs))
                self.thread.start()
            handler.json(202, job, {"Location": path, "Retry-After": "1"})
        finally:
            self.submission.release()

    def run(self, job, inputs):
        started = time.monotonic()
        running = started
        job_id = job["id"]
        folder = self.storage / job_id
        load_error = None

        def on_running():
            nonlocal running
            with self.lock:
                running = time.monotonic()
                self.jobs[job_id] = ({**job, "status": "running"}, None)

        try:
            folder.mkdir()
            result = self.engine.run(inputs, folder, on_running) if self.queued else self.engine.run(inputs, folder)
            finished = time.monotonic()
            path = job["status_url"]
            outcome = {
                "status": "succeeded", "artifacts": {name: f"{path}/{name}" for name in ARTIFACT_TYPES},
                "timing_ms": {
                    "job": round((finished - running) * 1000, 1),
                    "queue": round((running - started) * 1000, 1),
                    "since_worker_start": result.pop("since_worker_start_ms", round((finished - self.started) * 1000, 1)),
                    "model_load": result.pop("model_load_ms"),
                    "inference": result.pop("inference_ms"),
                },
                **result,
            }
        except Exception as exc:
            game_cancelled = isinstance(exc, VisionGameInterrupted)
            if not game_cancelled:
                logging.exception("3D job %s failed", job_id)
            shutil.rmtree(folder, ignore_errors=True)
            finished = time.monotonic()
            if not self.queued and self.engine.inference is None:
                load_error = "SAM 3D could not load. Check the worker log and restart the worker."
            outcome = {"status": "failed", "error": {
                    "code": ("gaming_active" if game_cancelled else
                             "engine_faulted" if load_error else "reconstruction_failed"),
                    "message": (str(exc) if self.queued and isinstance(exc, RuntimeError) else
                            load_error or "SAM 3D reconstruction failed. Check the worker log."),
            }}
        with self.lock:
            self.startup_error = load_error
            self.jobs[job_id] = ({**job, **outcome}, finished)
            self.active = None

    def read_job(self, handler, job_id, artifact):
        with self.lock:
            self.prune()
            entry = self.jobs.get(job_id)
            if entry is None:
                raise ApiError(404, "job_not_found", "The 3D job is unknown or has expired.")
            job, _ = entry
            if artifact and job["status"] != "succeeded":
                raise ApiError(409, "artifact_unavailable", f"The 3D job is {job['status']}.")
            if artifact:
                file = (self.storage / job_id / artifact).open("rb")
        if artifact:
            with file:
                length = file.seek(0, 2)
                file.seek(0)
                handler.stream(200, ARTIFACT_TYPES[artifact], length, file,
                               {"Content-Disposition": f'attachment; filename="{artifact}"'})
        else:
            handler.json(200, job, {"Retry-After": "1"} if job["status"] in {"queued", "running"} else {})


class NativeGateway(Worker):
    def __init__(self, *args, segmentation_root=None, reconstruction_enabled=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.segmentation_root = segmentation_root
        self.reconstruction_enabled = reconstruction_enabled
        self.segmentation = threading.Lock()

    def status(self):
        worker = super().status()
        if self.segmentation.locked():
            worker["active_requests"] += 1
            worker["state"] = "busy"
        states = self.engine.manager_states()
        try:
            gpu_policy = shared_policy(states) if all(states) else None
            policy_error = None
        except RuntimeError as exc:
            gpu_policy, policy_error = None, str(exc)
        result = {**worker, "service_kind": "object3d", "resource_policy": "automatic_handoff",
                "gpu_policy": gpu_policy, "gpu_policy_error": policy_error,
                "game_priority_active": game_blocked(states),
                "parallel_vision": self.engine.parallel_vision,
                "worker": worker, "peers": text_peers(self.engine.peers, states)}
        if self.engine.parallel_vision:
            result["vision_activity"] = self.engine.active_lanes()
        return result

    def handle(self, handler, path, match):
        if path != SAM2_SEGMENT:
            if path == JOBS and handler.command == "POST" and not self.reconstruction_enabled:
                raise ApiError(503, "model_unavailable", "Configure the prepared SAM 3D source and weights.")
            return super().handle(handler, path, match)
        if self.segmentation_root is None or not ipaddress.ip_address(handler.client_address[0]).is_loopback:
            raise ApiError(404, "not_found", "Read GET /docs for the vision routes.")
        if handler.headers.get_content_type() != "application/json":
            raise ApiError(415, "unsupported_media_type", "Send application/json.")
        try:
            body = json.loads(handler.read_body(65536))
            paths = body["frames"]
            if not isinstance(paths, list) or not 1 <= len(paths) <= 8:
                raise ValueError
            point = body.get("point")
            if point is not None and (len(paths) != 1 or not isinstance(point, list)
                                      or len(point) != 2 or any(type(value) is not int for value in point)):
                raise ValueError
            root = self.segmentation_root
            frames = [Path(path) for path in paths]
            output = Path(body["output_dir"])
            if not output.is_absolute() or not all(path.is_absolute() for path in frames):
                raise ValueError
            frames = [path.resolve() for path in frames]
            output = output.resolve()
            if (any(not path.is_relative_to(root) or not path.is_file()
                    or path.suffix.lower() not in {".jpg", ".jpeg", ".png"} for path in frames)
                    or not output.is_relative_to(root) or not output.parent.is_dir()):
                raise ValueError
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise bad_upload("Supply one to eight image paths and a new output directory under the configured segmentation root.") from exc
        if not self.segmentation.acquire(blocking=False):
            raise ApiError(429, "manager_busy", "A SAM 2 batch is already pending.", 5)
        try:
            result = self.engine.segment(frames, output, point)
        except FileExistsError as exc:
            raise ApiError(409, "output_exists", "Use a new SAM 2 output directory.") from exc
        except VisionGameInterrupted as exc:
            raise ApiError(503, "gaming_active", str(exc)) from exc
        except Exception as exc:
            logging.exception("SAM 2 batch failed")
            message = str(exc) if type(exc) is RuntimeError else "Read the SAM 2 worker and gateway logs."
            raise ApiError(503, "segmentation_failed", message) from exc
        finally:
            self.segmentation.release()
        handler.json(200, result)


class Server(http.server.ThreadingHTTPServer):
    # Limit upload and download threads, including connections still sending headers.
    daemon_threads = False
    allow_reuse_address = os.name != "nt"

    def __init__(self, address, backend, subnet):
        self.backend = backend
        self.subnet = subnet
        self.connections = threading.BoundedSemaphore(16)
        super().__init__(address, Handler)

    def verify_request(self, request, client_address):
        address = ipaddress.ip_address(client_address[0])
        return address.is_loopback or (self.subnet is not None and address in self.subnet)

    def process_request(self, request, client_address):
        if not self.connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "Light-Vision/1"
    timeout = 15

    def read_upload(self):
        content_type = self.headers.get("Content-Type") or ""
        if self.headers.get_content_type() != "multipart/form-data" or "\n" in content_type:
            raise ApiError(415, "unsupported_media_type", "Send multipart/form-data.")
        return self.read_body(MAX_UPLOAD)

    def read_body(self, limit):
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1:
            raise ApiError(411, "length_required", "Send one Content-Length and a fixed-length body.")
        if not re.fullmatch(r"[0-9]{1,10}", lengths[0]):
            raise bad_upload("Invalid Content-Length.")
        length = int(lengths[0])
        if length > limit:
            raise ApiError(413, "upload_too_large", f"Send at most {limit} bytes per request.")
        try:
            body = self.rfile.read(length)
        except TimeoutError as exc:
            raise bad_upload("The upload timed out.") from exc
        if len(body) != length:
            raise bad_upload("The upload ended before Content-Length bytes arrived.")
        return body

    def headers_for(self, status, content_type, length, extra):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        for key, value in extra.items():
            self.send_header(key, value)
        self.end_headers()

    def json(self, status, value, headers=None):
        body = json.dumps(value, allow_nan=False).encode("utf-8")
        self.headers_for(status, "application/json", len(body), headers or {})
        self.wfile.write(body)

    def stream(self, status, content_type, size, source, headers):
        self.headers_for(status, content_type, size, headers)
        shutil.copyfileobj(source, self.wfile, length=64 * 1024)

    def dispatch(self):
        path = self.path
        match = JOB_ROUTE.fullmatch(path)
        try:
            if self.command == "GET" and path == "/docs":
                body = DOCS.read_bytes()
                self.headers_for(200, "text/markdown; charset=utf-8", len(body), {})
                self.wfile.write(body)
            elif ((self.command == "GET" and (path in {"/health", "/manager/status"} or match))
                  or (self.command == "POST" and path == SAM2_SEGMENT
                      and isinstance(self.server.backend, NativeGateway))
                  or (self.command == "POST" and path == JOBS)):
                self.server.backend.handle(self, path, match)
            else:
                raise ApiError(404, "not_found", "Read GET /docs for the 3D job routes.")
        except ApiError as exc:
            extra = {"Retry-After": str(exc.retry_after)} if exc.retry_after else {}
            try:
                self.json(exc.status, {"error": {"code": exc.code, "message": str(exc)}}, extra)
            except OSError:
                pass  # The caller may have disconnected before the error response.
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True

    do_GET = do_POST = dispatch


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    parser.add_argument("--lan-subnet", type=ipaddress.IPv4Network)
    parser.add_argument("--worker-port", type=int, default=8094)
    parser.add_argument("--native", action="store_true", help="Schedule the native Windows worker automatically.")
    parser.add_argument("--parallel-vision", action="store_true", help="Share the native GPU turn between SAM 2 and SAM 3D.")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--pipeline", type=Path)
    parser.add_argument("--models-dir", type=Path, help="Directory with SAM 2, SAM 3D, and depth checkpoints.")
    parser.add_argument("--sam3d-source", type=Path, help="Prepared SAM 3D source directory.")
    parser.add_argument("--sam2-source", type=Path, help="Pinned SAM 2 source checkout.")
    parser.add_argument("--segmentation-root", type=Path, help="Allow local image paths and mask output here.")
    parser.add_argument("--runtime-dir", type=Path, default=Path(".local/vision"))
    parser.add_argument("--torch-home", type=Path, help="External cache for DINOv2 source and weights.")
    add_peer_arguments(parser)
    args = parser.parse_args()
    peers = peer_ports(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    worker = args.source is not None
    if worker != (args.pipeline is not None):
        parser.error("Set both --source and --pipeline to start a worker.")
    if worker and (args.host != "127.0.0.1" or args.lan_subnet is not None):
        parser.error("The GPU worker binds only to loopback. Use the Light server for client access.")
    if not worker and args.host != "127.0.0.1" and args.lan_subnet is None:
        parser.error("Set --lan-subnet for LAN access.")
    port = args.port if args.port is not None else (8094 if worker else 8093)
    if not worker and port == args.worker_port:
        parser.error("Use different ports for the gateway and the worker.")

    native = args.native and not worker
    if native and os.name != "nt":
        parser.error("The native GPU handoff requires Windows.")
    if args.parallel_vision and not native:
        parser.error("Parallel vision requires the native Windows gateway.")
    if native and (args.models_dir is None or (args.sam3d_source is None and args.sam2_source is None)):
        parser.error("Set --models-dir and configure at least one native model.")
    if native and args.sam3d_source is not None:
        if not (args.sam3d_source / "sam3d_objects/__init__.py").is_file():
            parser.error("Prepare the native SAM 3D source before starting the gateway.")
        for asset in ("sam3d-objects/checkpoints/pipeline.yaml", "sam3d-objects/moge-vitl/model.pt"):
            if not (args.models_dir / asset).is_file():
                parser.error(f"Expected {asset} under --models-dir.")
    if (args.sam2_source is None) != (args.segmentation_root is None):
        parser.error("Set both --sam2-source and --segmentation-root to enable segmentation.")
    if args.segmentation_root is not None and (not native or not args.segmentation_root.is_dir()):
        parser.error("Set --segmentation-root to an existing directory when running the native gateway.")
    if args.sam2_source and (not (args.sam2_source / "sam2").is_dir()
                             or not (args.models_dir / "sam2/sam2.1_hiera_large.pt").is_file()):
        parser.error("Install the pinned SAM 2 source and checkpoint.")
    if native and (len({port, args.light_port, args.d1_port}) != 3
                   or not all(1 <= p <= 65535 for p in (port, args.light_port, args.d1_port))):
        parser.error("Use distinct gateway and text manager ports from 1 to 65535.")
    storage_context = tempfile.TemporaryDirectory(prefix="light-object3d-") if worker or native else nullcontext()
    with storage_context as storage:
        backend = Gateway(args.worker_port, args.native)
        if native:
            from .native_handoff import VisionPaths
            from .vision_handoff import VisionHandoff
            from sam3d.R9700.sam3d_engine import read_input
            models = args.models_dir.resolve()
            paths = VisionPaths(
                sam3d_source=args.sam3d_source.resolve() if args.sam3d_source else None,
                pipeline=models / "sam3d-objects/checkpoints/pipeline.yaml",
                torch_home=(args.torch_home or models / "torch-cache").resolve(),
                runtime=args.runtime_dir.resolve(),
                sam2_source=args.sam2_source.resolve() if args.sam2_source else None,
                sam2_checkpoint=models / "sam2/sam2.1_hiera_large.pt",
            )
            segmentation_root = args.segmentation_root.resolve() if args.segmentation_root else None
            engine = VisionHandoff(port, Path(storage), probe, paths=paths, peers=peers, parallel=args.parallel_vision)
            backend = NativeGateway(engine, read_input,
                                    None, Path(storage), started, queued=True,
                                    segmentation_root=segmentation_root,
                                    reconstruction_enabled=args.sam3d_source is not None)
        if worker:
            engine, read_input, error = None, None, None
            gpu_lease = None
            try:
                from sam3d.R9700.sam3d_engine import Sam3dEngine, read_input
                if os.name == "nt" and args.pipeline.is_file():
                    from .native_gpu_lease import WindowsGpuLease
                    gpu_lease = WindowsGpuLease(probe, peers=peers)
                engine = Sam3dEngine(args.source.resolve(), args.pipeline.resolve())
            except Exception as exc:
                if gpu_lease is not None:
                    gpu_lease.release()
                logging.exception("Worker setup failed")
                error = str(exc) if type(exc) is RuntimeError else "Check the SAM 3D worker environment."
            backend = Worker(engine, read_input, error, Path(storage), started)
            # Hold the lease until Windows reclaims the worker's GPU allocations on exit.
        try:
            with Server((args.host, port), backend, args.lan_subnet) as server:
                logging.info("Listening on %s:%d", *server.server_address)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
        finally:
            if (worker or native) and backend.thread:
                backend.thread.join()
            if native:
                backend.engine.close()


if __name__ == "__main__":
    main()

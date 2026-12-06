"""Private process that owns native ROCm allocations for a GPU turn."""

import argparse
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np

from server.vision.native_gpu_lease import acquire_worker_gpu, add_peer_arguments, peer_ports
from server.vision.object3d_http_server import probe
from .sam3d_engine import Sam3dEngine


def publish(path, reply):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(reply, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gateway", type=int)
    parser.add_argument("source", type=Path)
    parser.add_argument("pipeline", type=Path)
    parser.add_argument("session", type=Path)
    parser.add_argument("--vision-job")
    parser.add_argument("--gpu-budget-mib", type=int, default=0)
    add_peer_arguments(parser)
    args = parser.parse_args()
    ready = args.session / "ready.json"
    try:
        _lease = acquire_worker_gpu(probe, args.gateway, args.vision_job, args.gpu_budget_mib,
                                    peers=peer_ports(args))
        engine = Sam3dEngine(args.source, args.pipeline)
    except Exception:
        logging.exception("Native worker startup failed")
        publish(ready, {"error": "The native worker could not start. Read the Object3D worker log."})
        return
    publish(ready, {"gpu": engine.gpu})
    # Closing the parent's pipe ends the session after any accepted job finishes.
    for line in sys.stdin:
        folder = Path(json.loads(line))
        inputs = None
        try:
            inputs = tuple(np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                           if (folder / f"{name}.npy").is_file() else None
                           for name in ("image", "mask", "pointmap"))
            result = engine.run(inputs, folder)
            result["since_worker_start_ms"] = round((time.monotonic() - started) * 1000, 1)
        except Exception as exc:
            logging.exception("Native reconstruction failed")
            result = {"error": "Native reconstruction failed. Read the Object3D worker log.",
                      "worker_faulted": engine.inference is None,
                      "out_of_memory": isinstance(exc, engine.torch.OutOfMemoryError)}
        finally:
            del inputs
        publish(folder / "result.json", result)
    # Windows releases the mutex at process exit with the native allocations.


if __name__ == "__main__":
    main()

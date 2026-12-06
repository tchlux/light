"""Reserve the Windows adapter using the Light and d1 memory policy."""

import ctypes
from ctypes import wintypes


PEERS = (("light", 8081), ("d1", 8091))
GPU_MUTEX = r"Global\LightVisionGpuLease"


def add_peer_arguments(parser):
    parser.add_argument("--light-port", type=int, default=8081)
    parser.add_argument("--d1-port", type=int, default=8091)


def peer_ports(args):
    return (("light", args.light_port), ("d1", args.d1_port))


def shared_policy(states):
    policy = states[0].get("gpu_policy")
    if any(state.get("gpu_policy") != policy for state in states[1:]):
        raise RuntimeError("Restart both managers with the same GPU priority policy.")
    return policy


def game_blocked(states):
    return any(state.get("games") or (state.get("gpu_policy") and state.get("game_priority_active"))
               for state in states)


class VisionGameInterrupted(RuntimeError):
    def __init__(self):
        super().__init__("A game started. The vision job was cancelled.")


def check_managers(probe, gateway_port=None, peers=PEERS):
    states = [probe(port, "/manager/status") for _, port in peers]
    shared_policy(states)
    if game_blocked(states):
        raise RuntimeError("The game or its cooldown is holding GPU priority.")
    revisions = set()
    for (name, _), status in zip(peers, states, strict=True):
        if status.get("service_kind") != name:
            raise RuntimeError(f"The {name} manager is unavailable. Start it before Object3D.")
        policy = status.get("memory_policy") or {}
        if gateway_port is not None:
            if status.get("object3d_gateway_port") != gateway_port or not status.get("object3d_handoff"):
                raise RuntimeError(f"The {name} manager has not accepted the automatic GPU handoff.")
        elif policy.get("profile") != "object3d":
            raise RuntimeError("Select the object3d memory profile on the local Light manager.")
        if (status.get("memory_policy_pending", True) or status.get("engine_pid", -1) != 0
                or status.get("engine_running", False)
                or status.get("active_requests", -1) != 0 or status.get("backend_active_requests", -1) != 0):
            raise RuntimeError(f"The {name} manager is draining. Wait for it to unload and restart the worker.")
        revisions.add(policy.get("revision"))
    if None in revisions or len(revisions) != 1:
        raise RuntimeError("Wait for both managers to apply the same memory policy and restart the worker.")


class WindowsMutex:
    def __init__(self, name, create=False):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.OpenMutexW.restype = wintypes.HANDLE
        kernel.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.CreateMutexW.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel = kernel
        self.handle = kernel.OpenMutexW(0x100001, False, name)
        if not self.handle and create:
            self.handle = kernel.CreateMutexW(None, False, name)
        if not self.handle:
            raise RuntimeError("Windows could not open the Object3D GPU handoff.")

    def acquire(self):
        return self.kernel.WaitForSingleObject(self.handle, 0) in (0, 0x80)

    def release(self):
        self.kernel.ReleaseMutex(self.handle)

    def close(self):
        self.kernel.CloseHandle(self.handle)


class WindowsGpuLease:
    def __init__(self, probe, gateway_port=None, peers=PEERS):
        self.mutex = WindowsMutex(GPU_MUTEX, create=gateway_port is None)
        if not self.mutex.acquire():
            self.mutex.close()
            raise RuntimeError("The Object3D GPU lease is in use.")
        try:
            check_managers(probe, gateway_port, peers)
        except BaseException:
            self.release()
            raise

    def release(self):
        self.mutex.release()
        self.mutex.close()


def acquire_worker_gpu(probe, gateway_port, vision_job=None, budget_mib=0, *, peers=PEERS):
    if not vision_job:
        return WindowsGpuLease(probe, gateway_port, peers)
    from .windows_vision_job import join_vision_job

    join_vision_job(vision_job)
    check_managers(probe, gateway_port, peers)
    if budget_mib:
        import torch

        total = torch.cuda.get_device_properties(0).total_memory
        fraction = min(1.0, (budget_mib << 20) / total)
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
    return None

from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision_queue import DecisionQueue, GpuUnavailable, QueueFull, batch_units


class Peer:
    def __init__(self):
        self.available = False
        self.calls = []
        self.fail = False
        self.defer_once = False
        self.called = threading.Event()

    def ready(self):
        return self.available

    def decide(self, job):
        self.calls.append(job["id"])
        self.called.set()
        if self.defer_once:
            self.defer_once = False
            raise GpuUnavailable("engine_loading")
        if self.fail:
            raise OSError("GPU worker stopped")
        return {"answers": {}, **job}


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.release = threading.Event()
        self.peer = Peer()
        def compute(job):
            self.release.wait(5)
            return {"answers": {}, **job}
        self.queue = DecisionQueue(compute, {"text": 1.0}, self.peer)
        self.addCleanup(self.release.set)
        self.addCleanup(self.queue.close)

    def put(self, name, seconds):
        return self.queue.submit({"id": name}, "text", seconds, 100)

    def test_strict_waiting_threshold_and_cancel(self):
        self.put("running", 100)
        five = self.put("five", 5)
        self.assertEqual(self.queue.stats()["queued_cpu_seconds"], 5)
        self.assertFalse(self.queue.stats()["gpu_requested"])
        extra = self.put("extra", 0.001)
        self.assertTrue(self.queue.stats()["gpu_requested"])
        self.queue.cancel(five)
        self.queue.cancel(extra)
        self.assertFalse(self.queue.stats()["gpu_requested"])
        self.assertTrue(extra.future.cancelled())

    def test_cost_accounts_for_each_text_rows_attention(self):
        self.assertEqual(batch_units(4, 171, True), 4 * 171)
        self.assertEqual(batch_units(4, 2048, True), 4 * batch_units(1, 2048, True))
        self.assertGreater(batch_units(1, 8062, True) * 0.012, 400)
        self.assertEqual(batch_units(1, 689, False), 689)

    def test_overflow_returns_to_cpu(self):
        self.peer.available = True
        self.put("first", 1)
        second = self.put("second", 6)
        self.assertEqual(second.future.result(timeout=2)["execution_device"], "gpu")
        self.assertEqual(self.peer.calls, ["second"])
        third = self.put("third", 1)
        self.release.set()
        self.assertEqual(third.future.result(timeout=2)["execution_device"], "cpu")
        self.assertEqual(self.queue.stats()["threshold_crossings"], 1)

    def test_gpu_failure_requeues_once(self):
        self.peer.available = self.peer.fail = True
        self.put("first", 1)
        second = self.put("second", 6)
        self.assertTrue(self.peer.called.wait(2))
        self.release.set()
        self.assertEqual(second.future.result(timeout=2)["execution_device"], "cpu")
        self.assertEqual(self.peer.calls, ["second"])
        self.assertEqual(self.queue.stats()["gpu_fallbacks"], 1)

    def test_transient_admission_keeps_the_same_caller(self):
        self.peer.available = self.peer.defer_once = True
        self.put("first", 1)
        second = self.put("second", 6)
        result = second.future.result(timeout=3)
        self.assertEqual((result["id"], result["execution_device"]), ("second", "gpu"))
        self.assertEqual(self.peer.calls, ["second", "second"])

    def test_queue_byte_limit(self):
        self.put("running", 1)
        self.queue.max_bytes = 100
        self.put("waiting", 1)
        with self.assertRaises(QueueFull):
            self.put("excess", 1)
        self.assertEqual(self.queue.stats()["queue_depth"], 1)


if __name__ == "__main__":
    unittest.main()

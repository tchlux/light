import unittest
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from tools.tool_loop import ToolLoopError, ToolLoopLimits, run_tool_loop


class ToolLoopTest(unittest.TestCase):
    def test_unknown_calls_are_bounded_and_not_executed(self):
        sent = 0
        executed = []

        def send(_messages):
            nonlocal sent
            sent += 1
            return {"usage": {"total_tokens": 10}, "choices": [{
                "message": {"role": "assistant", "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "run_1_command", "arguments": "{}"},
                }]}
            }]}

        with self.assertRaises(ToolLoopError) as caught:
            run_tool_loop([{"role": "user", "content": "x"}], send,
                          lambda name, args: executed.append((name, args)),
                          {"run_command"})
        self.assertEqual(caught.exception.invalid_calls, 3)
        self.assertEqual(sent, 3)
        self.assertEqual(executed, [])

    def test_valid_call_round_trips(self):
        calls = 0
        executed = []

        def send(messages):
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"usage": {"total_tokens": 2}, "choices": [{
                    "message": {"role": "assistant", "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "read_file",
                                     "arguments": '{"path":"x"}'},
                    }]}
                }]}
            self.assertEqual(messages[-1]["tool_call_id"], "call_1")
            self.assertEqual(messages[-1]["content"], "ok")
            return {"usage": {"total_tokens": 3}, "choices": [{
                "message": {"role": "assistant", "content": "done:ok"}
            }]}

        response = run_tool_loop([{"role": "user", "content": "x"}], send,
                                lambda name, args: executed.append((name, args)) or "ok",
                                {"read_file"})
        self.assertEqual(response["choices"][0]["message"]["content"], "done:ok")
        self.assertEqual(executed, [("read_file", {"path": "x"})])

    def test_repeated_signature_and_token_budget(self):
        def send(_messages):
            return {"usage": {"total_tokens": 1}, "choices": [{
                "message": {"role": "assistant", "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }]}
            }]}

        with self.assertRaises(ToolLoopError) as caught:
            run_tool_loop([], send, lambda _name, _args: "ok", {"read_file"},
                          ToolLoopLimits(max_total_tokens=100,
                                         max_repeated_signature=1))
        self.assertIn("repeated", caught.exception.reason)

        with self.assertRaises(ToolLoopError) as caught:
            run_tool_loop([], send, lambda _name, _args: "ok", {"read_file"},
                          ToolLoopLimits(max_total_tokens=1))
        self.assertIn("token", caught.exception.reason)


if __name__ == "__main__":
    unittest.main()

"""Bounded OpenAI-compatible tool-call recovery for Light clients."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable


class ToolLoopError(RuntimeError):
    """Raised when a tool loop cannot continue within its safety budget."""

    def __init__(self, reason: str, *, invalid_calls: int, tool_calls: int,
                 total_tokens: int, elapsed_seconds: float) -> None:
        super().__init__(reason)
        self.reason = reason
        self.invalid_calls = invalid_calls
        self.tool_calls = tool_calls
        self.total_tokens = total_tokens
        self.elapsed_seconds = elapsed_seconds


@dataclass(frozen=True)
class ToolLoopLimits:
    max_invalid_calls: int = 3
    max_repeated_signature: int = 2
    max_tool_calls: int = 32
    max_total_tokens: int = 32768
    max_elapsed_seconds: float = 120.0


def _json_arguments(value: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(value, dict):
        return value, None
    if not isinstance(value, str):
        return None, "arguments must be a JSON object"
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        return None, f"arguments are not valid JSON: {error.msg}"
    if not isinstance(parsed, dict):
        return None, "arguments must decode to a JSON object"
    return parsed, None


def run_tool_loop(
    initial_messages: list[dict[str, Any]],
    send: Callable[[list[dict[str, Any]]], dict[str, Any]],
    execute: Callable[[str, dict[str, Any]], Any],
    declared_tools: Iterable[str],
    limits: ToolLoopLimits = ToolLoopLimits(),
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run a bounded tool loop and return the final completion response.

    Unknown or malformed calls are never executed. The assistant message is
    retained for diagnostics, but the loop stops once its invalid-call budget,
    repeated-signature budget, token budget, or wall-time budget is reached.
    """
    if limits.max_invalid_calls < 1 or limits.max_repeated_signature < 1:
        raise ValueError("tool-loop budgets must be positive")
    messages = list(initial_messages)
    declared = set(declared_tools)
    started = clock()
    invalid_calls = 0
    tool_calls = 0
    total_tokens = 0
    signatures: dict[str, int] = {}

    def fail(reason: str) -> None:
        elapsed = clock() - started
        raise ToolLoopError(reason, invalid_calls=invalid_calls,
                            tool_calls=tool_calls, total_tokens=total_tokens,
                            elapsed_seconds=elapsed)

    while True:
        if clock() - started >= limits.max_elapsed_seconds:
            fail("tool loop exceeded elapsed-time budget")
        response = send(messages)
        usage = response.get("usage") or {}
        total_tokens += int(usage.get("total_tokens", 0) or 0)
        if total_tokens > limits.max_total_tokens:
            fail("tool loop exceeded token budget")
        choices = response.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            fail("completion response has no choice")
        message = choices[0].get("message") or {}
        if not isinstance(message, dict):
            fail("completion response has an invalid message")
        calls = message.get("tool_calls") or []
        if not calls:
            return response
        if not isinstance(calls, list):
            fail("tool_calls is not an array")
        messages.append(message)
        results: list[dict[str, Any]] = []
        for call in calls:
            tool_calls += 1
            if tool_calls > limits.max_tool_calls:
                fail("tool loop exceeded tool-call budget")
            call_id = call.get("id") if isinstance(call, dict) else None
            function = call.get("function") if isinstance(call, dict) else None
            name = function.get("name") if isinstance(function, dict) else None
            arguments, argument_error = _json_arguments(
                function.get("arguments") if isinstance(function, dict) else None)
            signature = json.dumps([name, arguments], sort_keys=True,
                                   separators=(",", ":"))
            signatures[signature] = signatures.get(signature, 0) + 1
            if (not isinstance(call_id, str) or not call_id or
                    not isinstance(name, str) or name not in declared or
                    argument_error is not None):
                invalid_calls += 1
                if invalid_calls >= limits.max_invalid_calls:
                    fail(argument_error or f"unknown or malformed tool: {name}")
                results.append({"role": "tool", "tool_call_id": call_id or "invalid",
                                "content": argument_error or f"unknown tool: {name}"})
                continue
            if signatures[signature] > limits.max_repeated_signature:
                fail("tool loop repeated the same tool-call signature")
            try:
                value = execute(name, arguments)
                content = value if isinstance(value, str) else json.dumps(value)
            except Exception as error:  # keep the model in the protocol loop
                content = json.dumps({"error": str(error)})
            results.append({"role": "tool", "tool_call_id": call_id,
                            "content": content})
        messages.extend(results)


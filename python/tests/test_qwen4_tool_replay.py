# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU tests for tools/quality/qwen4_tool_replay.py: synthetic engine/formatter, mocked HTTP."""

from __future__ import annotations

import hashlib
import json
import types
import unittest
from unittest import mock

import tools.quality.qwen4_tool_replay as replay

EXPECTED = {"name": "get_weather", "arguments": {"city": "Taipei", "opts": {"units": "c", "days": [1, 2]}}}
CASE = {
    "id": "weather-1",
    "messages": [{"role": "user", "content": "weather?"}],
    "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
    "effort": "low",
    "expected": EXPECTED,
}
OUT = [20, 21, 22, 23, 99]


def _digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


class FakeFmt:
    eos_ids = (99,)
    tok = object()

    def __init__(self):
        self.calls = []

    def prompt(self, messages, *, tools, reasoning_effort):
        self.calls.append((messages, tools, reasoning_effort))
        return types.SimpleNamespace(tolist=lambda: [10, 11, 12]), False


class FakeEngine:
    def __init__(self, events):
        self.events, self._i, self._widths, self.sampling = events, 0, iter((3, 2)), None

    def reset(self):
        self.events.append("reset")
        self._i = 0

    def set_sampling(self, **kw):
        self.sampling = kw

    def prefill(self, ids):
        self.events.append("prefill")
        self._i = 1
        return OUT[0]

    def step_draft(self, anchor, *, max_draft, stop_ids):
        self.events.append("step_draft")
        emitted = OUT[self._i : self._i + 2]
        self._i += len(emitted)
        return emitted, next(self._widths), len(emitted) - 1, 99 in emitted


class FakeStream:
    def __init__(self, tok, thinking, *, tools=None):
        pass

    def feed(self, ids, final=True):
        return [("content", "ignored"), ("tool_call", EXPECTED)]


class Qwen4ToolReplayTests(unittest.TestCase):
    def _measure(self, order):
        events, captured = [], {}
        engine, fmt, runner = FakeEngine(events), FakeFmt(), object()

        def http(eng, run, body, *, seed):
            events.append("http")
            captured.update(engine=eng, runner=run, body=body, seed=seed)
            return {
                "prompt_ids": [10, 11, 13],
                "output_ids": [20, 21, 99],
                "draft_widths": [1],
                "wall_s": 1.25,
                "cached": 0,
                "response": {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city": "Taipei", "opts": {"units": "c", "days": [1, 2]}}',
                                        }
                                    }
                                ]
                            },
                        }
                    ]
                },
            }

        args = types.SimpleNamespace(order=order, label="synthetic", trial=2, limit=8, seed=7)
        with (
            mock.patch("yasakani.qwen4_tokenizer.Qwen4OutputStream", FakeStream),
            mock.patch.object(replay, "http_trace", http),
        ):
            row, report = replay.measure(engine, fmt, runner, "test-model", CASE, args)
        return row, report, events, captured, engine, fmt, runner

    def test_first_difference(self):
        fd = replay.first_difference
        self.assertIsNone(fd([], []))
        self.assertIsNone(fd([1, 2], [1, 2]))
        self.assertEqual(fd([9, 2], [8, 2]), {"index": 0, "native": 9, "http": 8})
        self.assertEqual(fd([1, 2, 3], [1, 9, 3]), {"index": 1, "native": 2, "http": 9})
        self.assertEqual(fd([1, 2], [1, 2, 3]), {"index": 2, "native": None, "http": 3})
        self.assertEqual(fd([1, 2, 3], [1, 2]), {"index": 2, "native": 3, "http": None})

    def test_measure_native_and_http_orders(self):
        for order in ("native-first", "http-first"):
            with self.subTest(order=order):
                row, report, events, cap, engine, fmt, runner = self._measure(order)
                first, second = ("prefill", "http") if order == "native-first" else ("http", "prefill")
                self.assertLess(events.index(first), events.index(second))
                self.assertEqual(
                    cap,
                    {
                        "engine": engine,
                        "runner": runner,
                        "seed": 7,
                        "body": {
                            "model": "test-model",
                            "messages": CASE["messages"],
                            "tools": CASE["tools"],
                            "reasoning_effort": "low",
                            "max_tokens": 8,
                            "temperature": 0.0,
                            "seed": 7,
                            "stream": False,
                        },
                    },
                )
                self.assertEqual(engine.sampling, {"temperature": 0.0, "seed": 7})
                self.assertEqual(fmt.calls, [(CASE["messages"], CASE["tools"], "low")])
                self.assertEqual(
                    row,
                    {
                        "label": "synthetic",
                        "trial": 2,
                        "id": "weather-1",
                        "elapsed_s": 1.25,
                        "expected": EXPECTED,
                        "calls": [EXPECTED],
                        "finish_reason": "tool_calls",
                        "prompt_sha256": _digest([10, 11, 13]),
                        "output_sha256": _digest([20, 21, 99]),
                        "cached_tokens": 0,
                    },
                )
                self.assertEqual(
                    report,
                    {
                        "id": "weather-1",
                        "trial": 2,
                        "label": "synthetic",
                        "order": order,
                        "native_calls": [EXPECTED],
                        "native_eos": True,
                        "http_calls": [EXPECTED],
                        "http_finish": "tool_calls",
                        "native_output_sha256": _digest(OUT),
                        "http_output_sha256": _digest([20, 21, 99]),
                        "prompt_ids": {
                            "native": 3,
                            "http": 3,
                            "first_difference": {"index": 2, "native": 12, "http": 13},
                        },
                        "output_ids": {
                            "native": 5,
                            "http": 3,
                            "first_difference": {"index": 2, "native": 22, "http": 99},
                        },
                        "draft_widths": {
                            "native": 2,
                            "http": 1,
                            "first_difference": {"index": 0, "native": 3, "http": 1},
                        },
                    },
                )

    def test_measure_http_only_skips_native(self):
        row, report, events, _cap, _engine, fmt, _runner = self._measure("http-only")
        self.assertIsNone(report)
        self.assertNotIn("prefill", events)
        self.assertEqual(fmt.calls, [])
        self.assertEqual(
            (row["elapsed_s"], row["calls"], row["output_sha256"]), (1.25, [EXPECTED], _digest([20, 21, 99]))
        )

    def test_primer_is_untimed_and_split_control_matches(self):
        engine = FakeEngine([])
        args = types.SimpleNamespace(order="native-first", label="a", trial=1, limit=8, seed=7)
        trace = {
            "prompt_ids": [10, 11, 12],
            "output_ids": OUT,
            "draft_widths": [3, 2],
            "cached": 2,
            "wall_s": 1.0,
            "response": {"choices": [{"finish_reason": "stop", "message": {}}]},
        }
        primer = {**CASE, "id": "prime"}
        with (
            mock.patch.object(replay, "http_trace", side_effect=[{"wall_s": 8.0}, trace]) as post,
            mock.patch.object(replay, "direct", return_value={**trace, "calls": [], "eos": True}) as direct,
        ):
            row, report = replay.measure(engine, FakeFmt(), object(), "test", CASE, args, primer=primer)
        self.assertEqual(row["elapsed_s"], 1.0)
        self.assertEqual(post.call_count, 2)
        self.assertTrue(post.call_args.kwargs["allow_cached"])
        self.assertEqual(direct.call_args.kwargs, {"split": 2})
        assert report is not None
        self.assertEqual(report["primer"], "prime")
        self.assertTrue(report["split"]["matches_http"])


if __name__ == "__main__":
    unittest.main()

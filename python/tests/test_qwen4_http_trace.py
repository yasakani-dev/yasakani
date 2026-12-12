# SPDX-License-Identifier: Apache-2.0
"""CPU tests for tools/quality/qwen4_http_trace.py: real loopback HTTP, fake engine/runner.

The fake runner mimics the orchestrator dispatch onto the raw engine
(read_prompt -> step_draft / step) so the trace capture, cleanup and
rejection paths run without a GPU or a tokenizer folder.
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yasakani.core.types import Usage

_spec = importlib.util.spec_from_file_location("qwen4_http_trace", ROOT / "tools" / "quality" / "qwen4_http_trace.py")
assert _spec is not None and _spec.loader is not None
_ht = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ht)
http_trace = _ht.http_trace

PROMPT = [10, 11, 12]
EOS = 999
BODY = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}


class FakeEngine:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.cached = 0
        self.closed = False
        self._suppress_set = frozenset()
        self._i = 0

    def read_prompt(self, ids):
        self.calls.append("read_prompt")
        self._i = 1
        return self.script[0], self.cached

    def prefill(self, ids):
        self.calls.append("prefill")
        self._i = 1
        return self.script[0]

    def step(self, tok):
        self.calls.append("step")
        t = self.script[self._i]
        self._i += 1
        return t

    def step_draft(self, anchor, *, max_draft=8, stop_ids=()):
        self.calls.append("step_draft")
        k = min(3, len(self.script) - self._i)
        emitted = self.script[self._i : self._i + k]
        self._i += k
        return emitted, k, max(0, k - 1), False

    def prefill_logits(self, ids, *, reset=True):
        self.calls.append("prefill_logits")
        return [0.0]

    def reset(self):
        self.calls.append("reset")

    def close(self):
        self.closed = True


class PatchFailureEngine(FakeEngine):
    def __setattr__(self, name, value):
        if name == "step_draft":
            raise RuntimeError("patch boom")
        super().__setattr__(name, value)


class FakeRunner:
    model_id = "qwen4-35b-a3b"
    eos_ids = (EOS,)
    supports_cancel_cb = False

    def __init__(self, engine, mode="draft", completion_delta=0):
        self.engine = engine
        self.mode = mode
        self.completion_delta = completion_delta
        self.seen_seed: Any = None
        self.seen_temperature: Any = None
        self.seen_tools: Any = None

    def prepare_checked(self, params):
        return np.asarray(PROMPT, dtype=np.int32), True

    def run(self, params, emit, prepared: Any = None, eng=None, cancel_cb=None):
        self.seen_seed = getattr(params, "seed", None)
        self.seen_temperature = getattr(params, "temperature", None)
        self.seen_tools = getattr(params, "tools", None)
        prompt = prepared[0]
        if self.mode == "logits":
            self.engine.prefill_logits(prompt)
        first, _cached = self.engine.read_prompt(prompt)
        out = [first]
        if self.mode == "fail":
            raise RuntimeError("runner boom")
        while len(out) < len(self.engine.script):
            if self.mode == "step":
                out.append(self.engine.step(out[-1]))
            else:
                emitted, _nd, _na, _st = self.engine.step_draft(out[-1], max_draft=2, stop_ids=())
                out.extend(emitted)
        return Usage(prompt_tokens=len(PROMPT), completion_tokens=len(out) + self.completion_delta, finish="stop")


def restored(tc, engine):
    for name in ("read_prompt", "prefill", "step", "step_draft", "prefill_logits"):
        tc.assertNotIn(name, vars(engine), name)
    tc.assertFalse(engine.closed)


class HttpTraceTests(unittest.TestCase):
    def test_draft_trace(self):
        eng = FakeEngine([100, 101, 102, 103, 104])
        runner = FakeRunner(eng)
        r = http_trace(eng, runner, dict(BODY))
        self.assertEqual(r["prompt_ids"], PROMPT)
        self.assertEqual(r["output_ids"], [100, 101, 102, 103, 104])
        self.assertEqual(r["draft_widths"], [3, 1])
        self.assertEqual(r["response"]["usage"]["prompt_tokens"], 3)
        self.assertEqual(r["response"]["usage"]["completion_tokens"], 5)
        self.assertIsInstance(r["wall_s"], float)
        self.assertGreaterEqual(r["wall_s"], 0.0)
        self.assertEqual(runner.seen_seed, 42)
        self.assertEqual(runner.seen_temperature, 0.0)
        restored(self, eng)

    def test_single_step_trace(self):
        eng = FakeEngine([100, 101, 102])
        r = http_trace(eng, FakeRunner(eng, mode="step"), dict(BODY), seed=7)
        self.assertEqual(r["output_ids"], [100, 101, 102])
        self.assertEqual(r["draft_widths"], [])
        restored(self, eng)

    def test_tools_pass_through_unchanged_and_not_executed(self):
        eng = FakeEngine([100, 101])
        runner = FakeRunner(eng)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "Ping",
                    "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
                },
            }
        ]
        body = dict(BODY, tools=tools, tool_choice="auto")
        r = http_trace(eng, runner, body)
        self.assertEqual(r["output_ids"], [100, 101])
        self.assertEqual([t["function"]["name"] for t in runner.seen_tools], ["ping"])
        self.assertEqual(runner.seen_tools[0]["function"]["parameters"]["required"], ["x"])
        restored(self, eng)

    def test_eos_excluded_from_completion_count(self):
        eng = FakeEngine([100, 101, EOS])
        runner = FakeRunner(eng, mode="step", completion_delta=-1)
        r = http_trace(eng, runner, dict(BODY))
        self.assertEqual(r["output_ids"], [100, 101, EOS])
        self.assertEqual(r["response"]["usage"]["completion_tokens"], 2)
        restored(self, eng)

    def test_completion_mismatch_rejected(self):
        for delta, script in ((1, [100, 101]), (-1, [100, 101])):
            eng = FakeEngine(script)
            runner = FakeRunner(eng, mode="step", completion_delta=delta)
            with self.assertRaises(RuntimeError):
                http_trace(eng, runner, dict(BODY))
            restored(self, eng)

    def test_cached_prefill_rejected(self):
        eng = FakeEngine([100, 101])
        eng.cached = 2
        with self.assertRaises(RuntimeError):
            http_trace(eng, FakeRunner(eng, mode="step"), dict(BODY))
        restored(self, eng)

    def test_explicit_primer_retains_prompt_and_reports_hit(self):
        eng = FakeEngine([100, 101])
        eng.cached = 2
        result = http_trace(eng, FakeRunner(eng, mode="step"), dict(BODY), allow_cached=True)
        self.assertEqual(result["cached"], 2)
        self.assertEqual(result["prompt_ids"], PROMPT)
        self.assertEqual(result["output_ids"], [100, 101])
        restored(self, eng)

    def test_requested_prefix_reuse_must_hit(self):
        eng = FakeEngine([100, 101])
        with self.assertRaisesRegex(RuntimeError, "partial cache hit"):
            http_trace(eng, FakeRunner(eng, mode="step"), dict(BODY), allow_cached=True)
        restored(self, eng)

    def test_unsupported_logits_dispatch_rejected(self):
        eng = FakeEngine([100, 101])
        with self.assertRaises(RuntimeError):
            http_trace(eng, FakeRunner(eng, mode="logits"), dict(BODY))
        restored(self, eng)

    def test_suppressed_greedy_token_rejected(self):
        eng = FakeEngine([100, 101])
        eng._suppress_set = frozenset({100})
        with self.assertRaises(RuntimeError):
            http_trace(eng, FakeRunner(eng, mode="step"), dict(BODY))
        restored(self, eng)

    def test_runner_failure_restores_engine(self):
        eng = FakeEngine([100, 101])
        with self.assertRaises(RuntimeError):
            http_trace(eng, FakeRunner(eng, mode="fail"), dict(BODY))
        restored(self, eng)

    def test_config_failure_restores_engine(self):
        eng = FakeEngine([100, 101])
        with (
            mock.patch("yasakani.qwen4_runner.configure_server_config", side_effect=RuntimeError("cfg boom")),
            self.assertRaisesRegex(RuntimeError, "cfg boom"),
        ):
            http_trace(eng, FakeRunner(eng), dict(BODY))
        restored(self, eng)

    def test_server_constructor_failure_restores_engine(self):
        eng = FakeEngine([100, 101])
        with (
            mock.patch("yasakani.server.SingleServer", side_effect=RuntimeError("ctor boom")),
            self.assertRaisesRegex(RuntimeError, "ctor boom"),
        ):
            http_trace(eng, FakeRunner(eng), dict(BODY))
        restored(self, eng)

    def test_patch_failure_restores_engine(self):
        eng = PatchFailureEngine([100, 101])
        with self.assertRaises(RuntimeError):
            http_trace(eng, FakeRunner(eng), dict(BODY))
        for name in ("read_prompt", "prefill", "step"):
            self.assertNotIn(name, vars(eng), name)
        self.assertFalse(eng.closed)

    def test_unsupported_bodies_rejected_before_post(self):
        eng = FakeEngine([100])
        runner = FakeRunner(eng)
        bad = [
            dict(BODY, stream=True),
            dict(BODY, response_format={"type": "json_object"}),
            dict(BODY, temperature=0.7),
            dict(BODY, tool_choice="required"),
            dict(BODY, n=2),
            dict(BODY, max_tokens=0),
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}], "max_tokens": 4},
            {"max_tokens": 4},
        ]
        for body in bad:
            with self.assertRaises(ValueError, msg=repr(body)):
                http_trace(eng, runner, body)
        self.assertEqual(eng.calls, [])
        restored(self, eng)


if __name__ == "__main__":
    unittest.main()

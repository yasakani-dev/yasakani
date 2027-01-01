# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""MongrelKV unit, conformance, security, ConvCache/Orchestrator isolation, CLI, and HTTP tests."""
from __future__ import annotations

import base64
import dataclasses
import http.client
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import types
from typing import Any
import unittest

import numpy as np

from yasakani import cli, mongrelkv
from yasakani.chat import ChatParams, RequestError, Usage
from yasakani.conv_cache import ConvCache
from yasakani.server import ApiState, ServerConfig, bind

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_conformance_dir() -> Path | None:
    env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
    if env and Path(env).is_dir():
        return Path(env)
    mk_dir = os.environ.get("MONGRELKV_DIR")
    if mk_dir and (Path(mk_dir) / "conformance").is_dir():
        return Path(mk_dir) / "conformance"
    sibling = REPO_ROOT.parent / "mongrelkv" / "conformance"
    if sibling.is_dir():
        return sibling
    return None


def _has_mongrelkv_pkg() -> bool:
    try:
        import mongrelkv as _mk  # noqa: F401
        return True
    except ImportError:
        return False


class _FakeBuf:
    def __init__(self, cap: int):
        self.cap = cap
        self.freed = False

    def free(self):
        self.freed = True


class _FakeStateEngine:
    """Minimal stateful engine implementing ConvCache's contract for salt/sparse-SWA isolation tests."""

    def state_bytes(self) -> int:
        return 64

    def host_buffer(self, cap: int) -> _FakeBuf:
        return _FakeBuf(cap)

    def save_state(self, buf: _FakeBuf) -> int:
        return 64

    def restore_state(self, buf: _FakeBuf, nbytes: int) -> None:
        pass


class _FakeHttpEngine:
    max_ctx = 4096
    supports_kv_cache = False

    def __init__(self):
        self.injected = []
        self.cleared = 0

    def reset(self):
        pass

    def clear_mongrel_kv(self):
        self.cleared += 1


class _FakeHttpRunner:
    """Minimal ChatRunner stand-in to test live HTTP routes without requiring model weights on disk."""

    def __init__(self):
        self.engine = _FakeHttpEngine()
        self.vision = None
        self.last_params: ChatParams | None = None

    def count_prompt_tokens(self, params: ChatParams) -> int:
        return 8

    def prepare(self, params: ChatParams):
        return (np.asarray([1, 2, 3, 4], dtype=np.int32), False)

    def prepare_checked(self, params: ChatParams):
        return self.prepare(params)

    def run(self, params: ChatParams, emit, prepared=None, eng=None, **kw):
        self.last_params = params
        emit("content", "ok")
        return Usage(prompt_tokens=4, completion_tokens=1, finish="stop")


class TestMongrelKvUnit(unittest.TestCase):
    def test_zero_overhead_fast_path(self):
        self.assertEqual(mongrelkv.validate_mongrel_kv_request({}, None), (None, ""))
        self.assertEqual(
            mongrelkv.validate_mongrel_kv_request({"messages": [{"role": "user", "content": "hi"}]}, mongrelkv.MongrelKvConfig()),
            (None, ""),
        )

    def test_cache_salt_escaping_and_normative_formula(self):
        self.assertEqual(mongrelkv.escape_standard_cache_salt("tenant-a"), "tenant-a")
        self.assertEqual(mongrelkv.escape_standard_cache_salt("mongrelkv:deadbeef"), "standard:mongrelkv:deadbeef")
        plan, salt = mongrelkv.validate_mongrel_kv_request({"cache_salt": "mongrelkv:forged"}, None)
        self.assertIsNone(plan)
        self.assertEqual(salt, "standard:mongrelkv:forged")

        s1 = mongrelkv.compute_cache_salt(
            ["a" * 64], tenant_id="t1", pos_offset=0, system_prompt_sha256="b" * 64, base_fingerprint="c" * 64
        )
        s2 = mongrelkv.compute_cache_salt(
            ["a" * 64], tenant_id="t2", pos_offset=0, system_prompt_sha256="b" * 64, base_fingerprint="c" * 64
        )
        s3 = mongrelkv.compute_cache_salt(
            ["a" * 64], tenant_id="t1", pos_offset=16, system_prompt_sha256="b" * 64, base_fingerprint="c" * 64
        )
        self.assertTrue(s1.startswith("mongrelkv:") and len(s1) == 74)
        self.assertNotEqual(s1, s2)
        self.assertNotEqual(s1, s3)

    def test_cli_flags_both_serve_parsers(self):
        p1 = cli.build_parser()
        a1 = p1.parse_args([
            "serve",
            "--enable-mongrel-kv-dir", "/tmp/d1",
            "--enable-mongrel-kv-dir", "/tmp/d2",
            "--mongrel-kv-hmac-key-file", "/tmp/hmac.key",
            "--mongrel-kv-base-fingerprint", "/tmp/bfp.json",
            "--mongrel-kv-allow-inline",
            "--mongrel-kv-immutable-page-cache",
        ])
        cfg1 = mongrelkv.MongrelKvConfig.from_args(a1)
        self.assertEqual(cfg1.allowed_dirs, ("/tmp/d1", "/tmp/d2"))
        self.assertEqual(cfg1.hmac_key_file, "/tmp/hmac.key")
        self.assertEqual(cfg1.base_fingerprint_path, "/tmp/bfp.json")
        self.assertTrue(cfg1.allow_inline)
        self.assertTrue(cfg1.immutable_page_cache)

        a2 = p1.parse_args(["serve"])
        cfg2 = mongrelkv.MongrelKvConfig.from_args(a2)
        self.assertFalse(cfg2.immutable_page_cache)

    def test_conv_cache_salt_isolation_and_swa_sparse_refusal(self):
        eng = _FakeStateEngine()
        cc = ConvCache(1024 * 1024, min_tokens=2, grain=64)
        toks = np.asarray([10, 20, 30, 40], dtype=np.int32)
        q = np.asarray([10, 20, 30, 40, 50], dtype=np.int32)

        # Save unsalted and salted entries for identical token prefix
        self.assertTrue(cc.save(eng, toks, 50, cache_salt=""))
        self.assertTrue(cc.save(eng, toks, 50, cache_salt="mongrelkv:" + "a" * 64))
        # Sparse SWA entry MUST NEVER be admitted to ConvCache
        self.assertFalse(cc.save(eng, toks, 50, cache_salt="mongrelkv:" + "b" * 64, swa_sparse=True))

        # Exact salt isolation on find()
        self.assertIsNotNone(cc.find(q, cache_salt=""))
        self.assertIsNotNone(cc.find(q, cache_salt="mongrelkv:" + "a" * 64))
        self.assertIsNone(cc.find(q, cache_salt="mongrelkv:" + "c" * 64))
        self.assertIsNone(cc.find(q, cache_salt="standard:mongrelkv:" + "a" * 64))
        cc.close()

    def test_generate_with_mongrel_kv_clamps_max_new_to_context_room_and_clears_state(self):
        import ctypes as C
        from yasakani.engine import CONTEXT_MARGIN, Engine, PrefillContextOverflow

        eng = object.__new__(Engine)
        eng._lock = threading.RLock()
        eng._e = object()
        eng.max_ctx = 100
        eng._cancelled = False
        eng._active_cache_salt = ""
        eng._active_mongrel_kv = False
        decode_calls = [0]

        def fake_reset(_e):
            return 0

        def fake_clear(_e):
            return 0

        def fake_prefill(_e, _ptr, _n, first_ptr):
            C.cast(first_ptr, C.POINTER(C.c_int32))[0] = 7
            return 0

        def fake_decode(_e, out_ptr, _n):
            decode_calls[0] += 1
            C.cast(out_ptr, C.POINTER(C.c_int32))[0] = 7
            return 0

        eng._f = {
            "yskn_reset": fake_reset,
            "yskn_clear_mongrel_kv": fake_clear,
            "yskn_prefill": fake_prefill,
            "yskn_decode": fake_decode,
            "yskn_inject_mongrel_kv": lambda *a: 0,
        }
        eng._need_open = lambda: None
        eng._check = lambda rc: None
        eng._prepare_cancel = lambda cb: None
        eng.inject_mongrel_kv = lambda plan: (int(plan.n_tokens), False)

        # max_ctx=100, CONTEXT_MARGIN=64, n_tokens=20, suffix=10 -> room=6 -> max total tokens = 7.
        plan = types.SimpleNamespace(
            n_tokens=20, pos_offset=0, captured_token_origin=0, raw_bytes=b"x", cache_salt="mongrelkv:" + "a" * 64
        )
        res = eng.generate_with_mongrel_kv(plan, [1] * 10, max_new=32768, stop_ids=(99,))
        self.assertEqual(res.finish, "length")
        self.assertEqual(res.prompt_tokens, 10)
        expected_room = 100 - (20 + 10) - CONTEXT_MARGIN
        self.assertEqual(len(res.ids), expected_room + 1)
        self.assertEqual(decode_calls[0], expected_room)
        # finally-block cleans up active MongrelKV state on return.
        self.assertFalse(eng._active_mongrel_kv)
        self.assertEqual(eng._active_cache_salt, "")

        # Direct clear_mongrel_kv() also resets cached salt & active flag.
        eng._active_mongrel_kv = True
        eng._active_cache_salt = plan.cache_salt
        eng.clear_mongrel_kv()
        self.assertFalse(eng._active_mongrel_kv)
        self.assertEqual(eng._active_cache_salt, "")

        # Overflow (room < 1) fails closed with PrefillContextOverflow.
        overflow_plan = types.SimpleNamespace(
            n_tokens=26, pos_offset=0, captured_token_origin=0, raw_bytes=b"x", cache_salt="mongrelkv:" + "b" * 64
        )
        with self.assertRaises(PrefillContextOverflow):
            eng.generate_with_mongrel_kv(overflow_plan, [1] * 10, max_new=8, stop_ids=(99,))

    def test_orchestrator_forwards_salt_and_mongrel_kv_in_think_free_and_accounts_prefix_budget(self):
        from yasakani.core.adapter import BatchGenResult, EngineCaps
        from yasakani.core.dialect import PreparedTurn
        from yasakani.core.orchestrator import TurnOrchestrator

        recorded: list[tuple[Any, str]] = []

        class _FakeStream:
            in_reasoning = True
            think_end_at = None
            think_start_at = None
            reasoning_tokens = 0

            def feed_token(self, tok: int):
                return [("content", "x")]

            def flush(self):
                return []

        class _FakeBatchAdapter:
            max_ctx = 128
            eos_ids = (2,)
            suppressed_set = frozenset()
            suppressed_array = None
            caps = EngineCaps(
                execution_mode="batch_poll",
                supports_logits=True,
                supports_draft=False,
                vocab_size=16,
                padded_vocab_size=16,
            )

            def is_cancelled(self):
                return False

            def clear_cancel(self):
                pass

            def cancel(self):
                pass

            def set_sampling(self, smp):
                pass

            def clear_mongrel_kv(self):
                pass

            def generate_batch(self, prompt_ids, max_new, *, stop_ids=None, on_tokens=None, mongrel_kv=None, cache_salt=""):
                recorded.append((mongrel_kv, cache_salt))
                return BatchGenResult(ids=np.asarray([5, 2], dtype=np.int32), finish="stop", passes=1)

        class _FakeThinkDialect:
            arch = "gemma4"
            eos_ids = (2,)
            think_end_id = 3
            think_start_id = 4
            bridge_strategy = "none"
            required_tool_strategy = "none"

            def prepare_turn(self, params, *, vision=None, max_ctx=128):
                return PreparedTurn(
                    prompt_ids=np.asarray([10, 11, 12, 13], dtype=np.int32),
                    in_reasoning=True,
                    g4_can_think=True,
                )

            def create_tool_filter(self, params):
                return None

            def create_output_stream(self, prep, params, *, eos_ids, force_answer_mode=False, strip_g4_header=None):
                return _FakeStream()

            def create_loop_watch(self, prep, params, *, base=0, in_reasoning=None):
                return None

            def initial_constraint(self, prep, params):
                return None

            def on_token_constraint(self, tok, prev_mode, stream, cstate):
                return (None, None)

            def stop_prefix_tokens(self, ids, in_reasoning, eos_ids, stops):
                return len(ids)

        orch = TurnOrchestrator(
            _FakeBatchAdapter(),
            _FakeThinkDialect(),
            context_margin=16,
            min_output_room=0,
            min_tool_output_room=0,
        )
        # Standard thinking request with cache_salt MUST forward cache_salt in S3_THINK_FREE.
        orch.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=16, cache_salt="tenant-alpha"),
            lambda _k, _v: None,
        )
        self.assertEqual(recorded[-1], (None, "tenant-alpha"))

        # Thinking request with mongrel_kv MUST forward mongrel_kv + cache_salt in S3_THINK_FREE.
        mk = types.SimpleNamespace(n_tokens=20, pos_offset=0, cache_salt="mongrelkv:" + "c" * 64)
        orch.run(
            ChatParams(
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=16,
                mongrel_kv=mk,
                cache_salt=mk.cache_salt,
            ),
            lambda _k, _v: None,
        )
        self.assertEqual(recorded[-1], (mk, mk.cache_salt))

        # S6_CONSTRAINED rejects/terminates immediately when mk_n_tokens + len(prompt) leaves zero context room.
        prefill_called = [0]

        class _FakeConstrainedAdapter(_FakeBatchAdapter):
            def prefill_logits(self, prompt_ids, *, reset=True, visual=None, mongrel_kv=None, cache_salt=""):
                prefill_called[0] += 1
                return np.zeros(16, dtype=np.float32)

        class _FakeNoThinkDialect(_FakeThinkDialect):
            def prepare_turn(self, params, *, vision=None, max_ctx=128):
                return PreparedTurn(
                    prompt_ids=np.asarray([10, 11, 12, 13], dtype=np.int32),
                    in_reasoning=False,
                    g4_can_think=False,
                )

        orch_c = TurnOrchestrator(
            _FakeConstrainedAdapter(),
            _FakeNoThinkDialect(),
            context_margin=16,
            min_output_room=0,
            min_tool_output_room=0,
        )
        # max_ctx=128, context_margin=16 -> ctx_limit=112. mk.n_tokens=108 + prompt=4 -> rem=0 -> finish="length" without prefill!
        mk_full = types.SimpleNamespace(n_tokens=108, pos_offset=0, cache_salt="mongrelkv:" + "d" * 64)
        usage_c = orch_c.run(
            ChatParams(
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=32,
                response_format={"type": "json_object"},
                mongrel_kv=mk_full,
                cache_salt=mk_full.cache_salt,
            ),
            lambda _k, _v: None,
            prepared=PreparedTurn(prompt_ids=np.asarray([10, 11, 12, 13], dtype=np.int32), in_reasoning=False),
        )
        self.assertEqual(usage_c.finish, "length")
        self.assertEqual(prefill_called[0], 0)


@unittest.skipUnless(
    _has_mongrelkv_pkg() and _find_conformance_dir() is not None,
    "canonical mongrelkv package and conformance fixtures required",
)
class TestMongrelKvConformanceAndSecurity(unittest.TestCase):
    def setUp(self):
        self.conf = _find_conformance_dir()
        assert self.conf is not None
        self.tmp = Path(tempfile.mkdtemp(prefix="yskn_mk_py_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_positive_vectors_arch_gating_and_chsp_fail_closed(self):
        vectors = json.loads((self.conf / "vectors.json").read_text(encoding="utf-8"))
        cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(str(self.conf),))

        # Verify normative cache_salt_golden vector
        cs = vectors["security"]["cache_salt_golden"]
        self.assertEqual(
            mongrelkv.compute_cache_salt(
                cs["page_sha256s"],
                tenant_id=cs["tenant_id"],
                pos_offset=cs["pos_offset"],
                system_prompt_sha256=cs["system_prompt_sha256"],
                base_fingerprint=cs["base_fingerprint"],
            ),
            cs["expected_salt"],
        )

        for vec in vectors["positive"]:
            req = {"mongrel_kv": {"page_path": vec["path"], "sha256": vec["sha256"], "crc32": vec["crc32_hex"]}}
            if vec["format"] == "CHSP":
                with self.assertRaisesRegex(RequestError, "CHSP|unsupported"):
                    mongrelkv.validate_mongrel_kv_request(req, cfg)
            elif vec["format"] == "MKKV":
                plan, salt = mongrelkv.validate_mongrel_kv_request(req, cfg, arch="gemma4")
                assert plan is not None
                self.assertEqual(plan.fmt, "MKKV")
                self.assertEqual(plan.page_sha256, vec["sha256"])
                self.assertTrue(salt.startswith("mongrelkv:"))
                # Cross-architecture fail-closed: MKKV rejected on qwen4 / qwen35 / inkling2
                with self.assertRaisesRegex(RequestError, "unsupported"):
                    mongrelkv.validate_mongrel_kv_request(req, cfg, arch="qwen4")
                with self.assertRaisesRegex(RequestError, "unsupported"):
                    mongrelkv.validate_mongrel_kv_request(req, cfg, arch="qwen35")
            elif vec["format"] == "MHSP":
                plan, salt = mongrelkv.validate_mongrel_kv_request(req, cfg, arch="qwen4")
                assert plan is not None
                self.assertEqual(plan.fmt, "MHSP")
                self.assertEqual(plan.page_sha256, vec["sha256"])
                self.assertTrue(salt.startswith("mongrelkv:"))
                # Cross-architecture fail-closed: MHSP rejected on gemma4
                with self.assertRaisesRegex(RequestError, "unsupported"):
                    mongrelkv.validate_mongrel_kv_request(req, cfg, arch="gemma4")

    def test_all_negative_fixtures_fail_closed(self):
        vectors = json.loads((self.conf / "vectors.json").read_text(encoding="utf-8"))
        cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(str(self.conf),))
        for vec in vectors["negative"]:
            with self.assertRaises(RequestError, msg=f"negative vector {vec['id']} must fail closed"):
                mongrelkv.validate_mongrel_kv_request({"mongrel_kv": {"page_path": vec["path"]}}, cfg)
        for vec in vectors.get("negative_security", []):
            if vec["id"] == "corrupt_crc32":
                with self.assertRaises(RequestError):
                    mongrelkv.validate_mongrel_kv_request(
                        {"mongrel_kv": {"page_path": vec["page_path"], "crc32": vec["expected_crc32_hex"]}}, cfg
                    )

    def test_bound_bundle_provenance_and_thinking_guards(self):
        vectors = json.loads((self.conf / "vectors.json").read_text(encoding="utf-8"))
        bb = vectors["security"]["bound_bundle"]
        hmac_file = self.tmp / "hmac.key"
        hmac_file.write_text(bb["hmac_key_utf8"] + "\n", encoding="utf-8")
        os.chmod(hmac_file, 0o644)
        cfg = mongrelkv.MongrelKvConfig(
            allowed_dirs=(str(self.conf),),
            hmac_key_file=str(hmac_file),
            base_fingerprint_path=str(self.conf / bb["base_fingerprint_path"]),
        )
        bound_sys = "You are a concise, faithful assistant answering from memory."
        with self.assertRaises(RequestError, msg="0644 HMAC key file must fail closed"):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_path": bb["page_path"], "manifest_path": bb["manifest_path"]}},
                cfg,
                messages=[{"role": "system", "content": bound_sys}],
                arch="gemma4",
            )
        os.chmod(hmac_file, 0o600)
        plan, salt = mongrelkv.validate_mongrel_kv_request(
            {"mongrel_kv": {
                "page_path": bb["page_path"],
                "manifest_path": bb["manifest_path"],
                "system_prompt_sha256": bb["expected_system_prompt_sha256"],
                "runtime_oscar_rv_folded": bb["expected_is_oscar_rv_folded"],
                "crc32": bb["expected_crc32_hex"],
                "sha256": bb["expected_page_sha256"],
            }},
            cfg,
            messages=[{"role": "system", "content": bound_sys}, {"role": "user", "content": "hi"}],
            arch="gemma4",
        )
        assert plan is not None
        self.assertTrue(salt.startswith("mongrelkv:"))

        # Prompt-bound page without messages (or tampered system prompt) MUST fail closed
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_path": bb["page_path"], "manifest_path": bb["manifest_path"]}},
                cfg,
                messages=None,
            )
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_path": bb["page_path"], "manifest_path": bb["manifest_path"]}},
                cfg,
                messages=[{"role": "system", "content": "tampered"}],
            )
        # Wrong is_oscar_rv_folded fails closed
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {
                    "page_path": bb["page_path"],
                    "manifest_path": bb["manifest_path"],
                    "system_prompt_sha256": bb["expected_system_prompt_sha256"],
                    "runtime_oscar_rv_folded": not bb["expected_is_oscar_rv_folded"],
                }},
                cfg,
                messages=[{"role": "system", "content": bound_sys}],
            )
        # All thinking / reasoning controls fail closed
        for bad in (
            {"mongrel_kv": {"page_path": bb["page_path"]}, "enable_thinking": True},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "reasoning_effort": "high"},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "reasoning": {"effort": "high"}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "reasoning": {"summary": "auto"}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "thinking": {"type": "enabled"}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "thinking_budget": 128},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "chat_template_kwargs": {"reasoning_effort": "low"}},
        ):
            with self.assertRaises(RequestError, msg=f"thinking control must fail closed: {bad}"):
                mongrelkv.validate_mongrel_kv_request(bad, cfg, messages=[{"role": "system", "content": bound_sys}])

    def test_adversarial_filesystem_symlinks_traversal_fifo_and_inline(self):
        allowed = self.tmp / "allowed"
        outside = self.tmp / "outside"
        allowed.mkdir()
        outside.mkdir()
        src = self.conf / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv"
        shutil.copyfile(src, allowed / "good.mkkv")
        shutil.copyfile(src, outside / "secret.mkkv")
        (allowed / "leaf_sym.mkkv").symlink_to(outside / "secret.mkkv")
        (allowed / "dir_sym").symlink_to(outside)
        os.mkfifo(allowed / "trap.mkkv")

        cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(str(allowed),))
        for bad in ("../outside/secret.mkkv", str(outside / "secret.mkkv"), "leaf_sym.mkkv",
                    "dir_sym/secret.mkkv", "trap.mkkv", "good.mkkv\x00x"):
            with self.assertRaises(RequestError, msg=f"path {bad!r} must fail closed"):
                mongrelkv.validate_mongrel_kv_request({"mongrel_kv": {"page_path": bad}}, cfg)

        # Inline disabled by default; opt-in bounded succeeds
        b64 = base64.b64encode(src.read_bytes()).decode("ascii")
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request({"mongrel_kv": {"page_b64": b64}}, mongrelkv.MongrelKvConfig())
        plan, salt = mongrelkv.validate_mongrel_kv_request(
            {"mongrel_kv": {"page_b64": b64}}, mongrelkv.MongrelKvConfig(allow_inline=True)
        )
        assert plan is not None
        self.assertTrue(salt.startswith("mongrelkv:"))


@unittest.skipUnless(
    _has_mongrelkv_pkg() and _find_conformance_dir() is not None,
    "canonical mongrelkv package and conformance fixtures required",
)
class TestMongrelKvHttpEndpoints(unittest.TestCase):
    def setUp(self):
        self.conf = _find_conformance_dir()
        assert self.conf is not None
        cfg = ServerConfig(
            port=0,
            model_id="test-gemma4",
            mongrel_kv=mongrelkv.MongrelKvConfig(allowed_dirs=(str(self.conf),)),
            arch="gemma4",
        )
        self.state = ApiState(cfg)
        self.runner = _FakeHttpRunner()
        self.state.runner = self.runner
        self.httpd = bind(self.state)
        self.port = self.httpd.server_address[1]
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def _get(self, path: str) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", path, headers={"Host": f"127.0.0.1:{self.port}"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw.startswith("{") else {"raw": raw}
        finally:
            conn.close()

    def test_props_advertises_mongrelkv_capabilities_fail_closed(self):
        st, body = self._get("/props")
        self.assertEqual(st, 200)
        self.assertTrue(body.get("supports_mongrel_kv_v2"))
        self.assertEqual(body.get("mongrel_kv_formats"), ["mkkv"])

        orig_arch = self.state.cfg.arch
        orig_mk = self.state.cfg.mongrel_kv
        try:
            self.state.cfg.arch = "qwen4"
            st, body = self._get("/props")
            self.assertEqual(st, 200)
            self.assertEqual(body.get("mongrel_kv_formats"), ["mhsp"])

            self.state.cfg.arch = "qwen38"
            st, body = self._get("/props")
            self.assertEqual(st, 200)
            self.assertNotIn("supports_mongrel_kv_v2", body)

            self.state.cfg.arch = "gemma4"
            self.state.cfg.mongrel_kv = mongrelkv.MongrelKvConfig()
            st, body = self._get("/props")
            self.assertEqual(st, 200)
            self.assertNotIn("supports_mongrel_kv_v2", body)
        finally:
            self.state.cfg.arch = orig_arch
            self.state.cfg.mongrel_kv = orig_mk

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(
                "POST",
                path,
                body=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{self.port}"},
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw.startswith("{") else {"raw": raw}
        finally:
            conn.close()

    def test_chat_messages_and_responses_http_validation(self):
        # 1. /v1/chat/completions: traversal -> HTTP 400 pre-stream (both stream=False and stream=True)
        for stream in (False, True):
            st, _ = self._post("/v1/chat/completions", {
                "model": "test-gemma4",
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv": {"page_path": "../escape.mkkv"},
            })
            self.assertEqual(st, 400)

        # 2. /v1/chat/completions: valid MKKV -> HTTP 200, enable_thinking forced False, salted plan passed
        st, body = self._post("/v1/chat/completions", {
            "model": "test-gemma4",
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(st, 200, body)
        assert self.runner.last_params is not None
        self.assertIsNotNone(self.runner.last_params.mongrel_kv)
        self.assertIs(self.runner.last_params.template_kwargs.get("enable_thinking"), False)
        self.assertTrue(self.runner.last_params.cache_salt.startswith("mongrelkv:"))

        # 3. /v1/chat/completions: standard request with spoofed cache_salt gets escaped
        st, _ = self._post("/v1/chat/completions", {
            "model": "test-gemma4",
            "messages": [{"role": "user", "content": "hi"}],
            "cache_salt": "mongrelkv:forged",
        })
        self.assertEqual(st, 200)
        assert self.runner.last_params is not None
        self.assertIsNone(self.runner.last_params.mongrel_kv)
        self.assertEqual(self.runner.last_params.cache_salt, "standard:mongrelkv:forged")

        # 4. /v1/messages (Anthropic): valid MKKV -> 200; thinking=enabled -> 400; CHSP -> 400
        st, _ = self._post("/v1/messages", {
            "model": "test-gemma4",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(st, 200)
        st, _ = self._post("/v1/messages", {
            "model": "test-gemma4",
            "max_tokens": 16,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(st, 400)
        st, _ = self._post("/v1/messages", {
            "model": "test-gemma4",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv": {"page_path": "positive/chsp_v1.chsp"},
        })
        self.assertEqual(st, 400)

        # 5. /v1/responses: valid MKKV -> 200; reasoning.effort=high -> 400; multimodal -> 400
        st, _ = self._post("/v1/responses", {
            "model": "test-gemma4",
            "input": "hi",
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(st, 200)
        st, _ = self._post("/v1/responses", {
            "model": "test-gemma4",
            "input": "hi",
            "reasoning": {"effort": "high"},
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(st, 400)
        st, _ = self._post("/v1/responses", {
            "model": "test-gemma4",
            "input": [{"type": "message", "role": "user",
                       "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}],
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(st, 400)

        # 6. --parallel scheduler rejects MongrelKV AND non-empty cache_salt fail-closed with HTTP 400
        self.state.sched = object()
        try:
            st, _ = self._post("/v1/chat/completions", {
                "model": "test-gemma4",
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
            })
            self.assertEqual(st, 400)
            st, _ = self._post("/v1/chat/completions", {
                "model": "test-gemma4",
                "messages": [{"role": "user", "content": "hi"}],
                "cache_salt": "tenant-a",
            })
            self.assertEqual(st, 400)
        finally:
            self.state.sched = None

    def test_round2_security_and_adapter_regressions(self) -> None:
        """Regression suite covering MongrelKV security and adapter hardening."""
        from yasakani.core.dialect import PreparedTurn
        from yasakani.core.orchestrator import TurnOrchestrator, _call_prefill_logits
        from yasakani.core.types import ChatParams, RequestError
        from yasakani.families.qwen38 import LibYsknEngineAdapter
        from yasakani.families.qwen4 import Qwen4EngineAdapter
        from yasakani.server import parse_chat_request

        mk_ref = {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"}

        # [P1-1] Adversarial thinking/reasoning/effort/budget/media bypasses across all 3 endpoints
        for bad_chat in (
            {"thinking": {}},
            {"thinking": {"type": "disabled", "budget_tokens": 2048}},
            {"reasoning": {"budget_tokens": 1024}},
            {"reasoning": {"max_tokens": 1024}},
            {"chat_template_kwargs": {"thinking_budget": 1024}},
            {"chat_template_kwargs": {"preserve_thinking": True}},
            {"chat_template_kwargs": {"thinking_mode": "enabled"}},
            {"chat_template_kwargs": {"thinking": {"type": "disabled", "budget_tokens": 2048}}},
            {"output_config": {"effort": "high"}},
            {"messages": [{"role": "user", "content": [{"image_url": {"url": "http://x"}}]}]},
        ):
            payload = {"model": "test-gemma4", "messages": [{"role": "user", "content": "hi"}], "mongrel_kv": mk_ref}
            payload.update(bad_chat)
            st, _ = self._post("/v1/chat/completions", payload)
            self.assertEqual(st, 400, f"/v1/chat/completions accepted adversarial payload: {bad_chat!r}")

        for bad_msg in (
            {"output_config": {"effort": "high"}},
            {"output_config": {"effort": "low"}},
            {"thinking": {"type": "disabled", "budget_tokens": 2048}},
        ):
            payload = {
                "model": "test-gemma4",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv": mk_ref,
            }
            payload.update(bad_msg)
            st, _ = self._post("/v1/messages", payload)
            self.assertEqual(st, 400, f"/v1/messages accepted adversarial payload: {bad_msg!r}")

        for bad_resp in (
            {"reasoning_effort": "high"},
            {"thinking_budget_tokens": 1024},
            {"thinking_token_budget": 1024},
            {"reasoning_budget": 1024},
            {"reasoning_budget_tokens": 1024},
            {"reasoning_max_tokens": 1024},
            {"output_config": {"effort": "high"}},
        ):
            payload = {"model": "test-gemma4", "input": "hi", "mongrel_kv": mk_ref}
            payload.update(bad_resp)
            st, _ = self._post("/v1/responses", payload)
            self.assertEqual(st, 400, f"/v1/responses accepted adversarial payload: {bad_resp!r}")

        # Server default_thinking_budget > 0 must be forced to 0 when mongrel_kv is active
        cfg_tb = types.SimpleNamespace(
            model_id="test-gemma4",
            arch="gemma4",
            default_max_tokens=64,
            max_tokens_cap=128,
            default_thinking_budget=2048,
            default_temperature=0.0,
            default_top_p=1.0,
            default_top_k=1,
            default_min_p=0.0,
            default_loop_guard=0,
            mongrel_kv=self.state.cfg.mongrel_kv,
        )
        p_mk = parse_chat_request(
            {"model": "test-gemma4", "messages": [{"role": "user", "content": "hi"}], "mongrel_kv": mk_ref},
            cfg_tb,
        )
        self.assertIsNotNone(p_mk.mongrel_kv)
        self.assertEqual(p_mk.thinking_budget, 0)
        self.assertEqual(p_mk.template_kwargs.get("enable_thinking"), False)
        self.assertNotIn("reasoning_effort", p_mk.template_kwargs)

        # [P0-3] Engine / LibYsknEngineAdapter cache_salt isolation triggers reset across tenants
        class _FakeNativeEngine:
            max_ctx = 256
            supports_logits = True

            def __init__(self) -> None:
                self.resets = 0
                self.salts: list[str] = []
                self._active = ""

            def reset(self) -> None:
                self.resets += 1
                self._active = ""

            def generate(self, prompt_ids, max_new, *, stop_ids=None, on_tokens=None, cache_salt=""):
                if cache_salt != self._active:
                    self.resets += 1
                    self._active = cache_salt
                self.salts.append(cache_salt)
                return types.SimpleNamespace(ids=[1], finish="stop")

        fake_eng = _FakeNativeEngine()
        adapter_38 = LibYsknEngineAdapter(fake_eng)
        adapter_38.generate_batch(np.array([1, 2], dtype=np.int32), 4, stop_ids=None, cache_salt="tenant-a")
        self.assertEqual(fake_eng.resets, 1)
        adapter_38.generate_batch(np.array([1, 2], dtype=np.int32), 4, stop_ids=None, cache_salt="tenant-a")
        self.assertEqual(fake_eng.resets, 1)
        adapter_38.generate_batch(np.array([1, 2], dtype=np.int32), 4, stop_ids=None, cache_salt="tenant-b")
        self.assertEqual(fake_eng.resets, 2)
        self.assertEqual(fake_eng.salts, ["tenant-a", "tenant-a", "tenant-b"])

        # [P0-4] Qwen4EngineAdapter.prefill_logits honors mongrel_kv & cache_salt (constrained JSON path)
        class _FakeQwen4Engine:
            max_ctx = 512
            vocab_size = 16
            supports_vision = False

            def __init__(self) -> None:
                self.calls: list[tuple[Any, str]] = []
                self._logits = np.arange(16, dtype=np.float32)

            def read_prompt(self, ids, *, cache_salt="", mongrel_kv=None):
                self.calls.append((mongrel_kv, cache_salt))
                return 3, int(getattr(mongrel_kv, "n_tokens", 0))

            def get_logits(self, *, copy=False):
                return self._logits.copy() if copy else self._logits

            def prefill_logits(self, ids, *, reset=True, mongrel_kv=None, cache_salt=""):
                self.read_prompt(ids, cache_salt=cache_salt, mongrel_kv=mongrel_kv)
                return self.get_logits(copy=True)

        q4_fake = _FakeQwen4Engine()
        q4_adapter = Qwen4EngineAdapter(q4_fake)
        logits = _call_prefill_logits(
            q4_adapter,
            np.array([1, 2, 3], dtype=np.int32),
            reset=False,
            mongrel_kv=p_mk.mongrel_kv,
            cache_salt=p_mk.cache_salt,
        )
        self.assertEqual(logits.shape, (16,))
        self.assertEqual(len(q4_fake.calls), 1)
        self.assertIs(q4_fake.calls[0][0], p_mk.mongrel_kv)
        self.assertEqual(q4_fake.calls[0][1], p_mk.cache_salt)

        # [P1-2] Pre-stream prepare_checked enforces pos_offset & n_tokens + len(prompt) bounds -> HTTP 400
        class _FakeDialect:
            arch = "gemma4"

            def prepare_turn(self, params, *, vision=None, max_ctx=128):
                return PreparedTurn(prompt_ids=np.array([10, 11, 12, 13], dtype=np.int32), in_reasoning=False)

        orch = TurnOrchestrator(
            types.SimpleNamespace(max_ctx=100),
            _FakeDialect(),
            context_margin=16,
            min_output_room=0,
            min_tool_output_room=0,
        )
        bad_pos = dataclasses.replace(p_mk.mongrel_kv, pos_offset=4)
        with self.assertRaises(RequestError):
            orch.prepare_checked(ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=8, mongrel_kv=bad_pos))
        bad_len = dataclasses.replace(p_mk.mongrel_kv, pos_offset=0, n_tokens=80)
        with self.assertRaises(RequestError):
            orch.prepare_checked(ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=8, mongrel_kv=bad_len))

        # [P2-1] compute_cache_salt normalizes case/whitespace and rejects NUL / invalid pos_offset
        s_lo = mongrelkv.compute_cache_salt(
            ["a" * 64], tenant_id="t", pos_offset=0, system_prompt_sha256="b" * 64, base_fingerprint="c" * 64
        )
        s_hi = mongrelkv.compute_cache_salt(
            ["  " + "A" * 64 + "  "],
            tenant_id="t",
            pos_offset=0,
            system_prompt_sha256="B" * 64,
            base_fingerprint="C" * 64,
        )
        self.assertEqual(s_lo, s_hi)
        for bad_kwargs in (
            {"pos_offset": -1},
            {"pos_offset": 1 << 32},
            {"pos_offset": True},
            {"tenant_id": "bad\x00id"},
            {"system_prompt_sha256": "a\x00b"},
            {"base_fingerprint": "a\x00b"},
        ):
            with self.assertRaises(RequestError):
                mongrelkv.compute_cache_salt(["a" * 64], **bad_kwargs)
        with self.assertRaises(RequestError):
            mongrelkv.compute_cache_salt(["a\x00b"])

        # [P1-3] previous_response_id + mongrel_kv rejected upfront before splicing, plus effort/max_thinking_tokens
        st, _ = self._post(
            "/v1/responses",
            {
                "model": "test-gemma4",
                "input": "continue",
                "previous_response_id": "resp_prior",
                "mongrel_kv": mk_ref,
            },
        )
        self.assertEqual(st, 400, "/v1/responses accepted previous_response_id with mongrel_kv")
        from yasakani import responses as yresp

        store = yresp.ResponseStore()
        with self.assertRaises(RequestError):
            yresp.parse_request(
                {
                    "input": "continue",
                    "previous_response_id": "resp_prior",
                    "mongrel_kv": mk_ref,
                },
                cfg_tb,
                store,
            )
        for bad_field in (
            {"max_thinking_tokens": 128},
            {"effort": "high"},
            {"effort_name": "medium"},
            {"reasoning": {}},
            {"clear_thinking": False},
            {"chat_template_kwargs": {"effort": "high"}},
            {"chat_template_kwargs": {"max_thinking_tokens": 64}},
            {"chat_template_kwargs": {"clear_thinking": False}},
            {"chat_template_kwargs": {"reasoning": {"effort": "high"}}},
            {"chat_template_kwargs": {"reasoning": {}}},
            {"chat_template_kwargs": {"output_config": {"effort": "high"}}},
        ):
            with self.assertRaises(RequestError, msg=f"should reject {bad_field}"):
                mongrelkv.validate_no_thinking_fields(bad_field)

        # Reject non-standard JSON NaN/Infinity constants in strict JSON parser
        for bad_json in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.assertRaises(ValueError):
                mongrelkv._loads_json_no_dups(bad_json)

        # MHSP header enable_thinking != 0 fails closed
        mhsp_raw = bytearray((self.conf / "positive" / "mhsp_v1.mhsp").read_bytes())
        mhsp_raw[226] = 1
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_b64": base64.b64encode(bytes(mhsp_raw)).decode("ascii")}},
                mongrelkv.MongrelKvConfig(allow_inline=True),
                arch="qwen4",
            )

    def test_fast_validation_single_read_single_sha256_and_zero_fp32_dequant(self) -> None:
        """Verify disk page is read ONCE, page SHA-256 & CRC32 run ONCE, and MKKV skips FP32 dequantization."""
        import hashlib
        from unittest import mock
        import zlib
        from mongrelkv import mkkv as mk_mkkv
        from mongrelkv import security as mk_sec

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rng = np.random.default_rng(7)
            layers_kv = {
                lid: (
                    (rng.standard_normal((8, 4, 512), dtype=np.float32) * 0.25).astype(np.float32),
                    (rng.standard_normal((8, 4, 512), dtype=np.float32) * 0.25).astype(np.float32),
                )
                for lid in (5, 11, 17, 23)
            }
            v2_blob = mk_mkkv.encode_mkkv_v2(
                scope="fa_5_11_17_23",
                n_tokens=8,
                layers_kv=layers_kv,
                layer_quants={
                    5: mk_mkkv.KvQuantKind.INT4_G32,
                    11: mk_mkkv.KvQuantKind.INT4_G32,
                    17: mk_mkkv.KvQuantKind.INT4_G32,
                    23: mk_mkkv.KvQuantKind.INT8_G32,
                },
                n_kv_heads=4,
            )
            page_file = d / "sample_v2.mkkv"
            page_file.write_bytes(v2_blob)
            raw_side = b"source-bytes-for-single-read-check"
            (d / "sample_v2.raw").write_bytes(raw_side)
            hmac_key = b"unit-test-hmac-key-0123456789abcdef"
            key_file = d / "hmac.key"
            key_file.write_bytes(hmac_key + b"\n")
            os.chmod(key_file, 0o600)

            mf = {
                "memory_id": 1, "revision_id": 1, "parent_id": None, "lineage_id": 1,
                "principal_scope": [1, 1], "policy_generation": 1, "transaction_generation": 1,
                "valid_from_ts": 1, "valid_to_ts": 0,
                "content_hash": hashlib.sha256(raw_side).hexdigest(),
                "source_byte_ranges": [[0, len(raw_side)]],
                "tokenizer_fingerprint": "tok", "token_ids": [1], "byte_token_map": [[0, 0]],
                "embedder_fingerprint": "none", "representation_kind": "mongrel_kv",
                "model_fingerprint": "mod", "adapter_fingerprint": None,
                "layer_set": [5, 11, 17, 23], "shape": [4, 8, 4],
                "dtype": "mixed_v2", "quantization": "mixed_v2",
                "position_contract": "rope_delta", "payload_reference": "sample_v2.mkkv",
                "checksum": mk_sec.compute_combined_page_checksum(raw_side, v2_blob),
                "enable_thinking": False,
            }
            mf["manifest_hmac_hex"] = mk_sec.sign_manifest_hmac(mf, hmac_key)
            (d / "sample_v2.manifest.json").write_text(json.dumps(mf), encoding="utf-8")

            exp_sha = hashlib.sha256(v2_blob).hexdigest()
            exp_crc = zlib.crc32(v2_blob) & 0xFFFFFFFF
            cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(str(d),), hmac_key_file=str(key_file))
            req = {"mongrel_kv": {"page_path": "sample_v2.mkkv", "sha256": exp_sha, "crc32": f"{exp_crc:08x}"}}

            # Count opens of sample_v2.mkkv, page-sized sha256/crc32 calls, and forbid parse_mkkv / dequantize_mkkv_tensor
            orig_open = os.open
            orig_sha256 = hashlib.sha256
            orig_crc32 = zlib.crc32
            page_opens = 0
            page_sha_calls = 0
            page_crc_calls = 0

            def counting_open(path, *args, **kwargs):
                nonlocal page_opens
                if str(path).endswith("sample_v2.mkkv"):
                    page_opens += 1
                return orig_open(path, *args, **kwargs)

            def counting_sha256(data=b"", *args, **kwargs):
                nonlocal page_sha_calls
                if isinstance(data, (bytes, bytearray, memoryview)) and len(data) == len(v2_blob):
                    page_sha_calls += 1
                return orig_sha256(data, *args, **kwargs)

            def counting_crc32(data, *args, **kwargs):
                nonlocal page_crc_calls
                if isinstance(data, (bytes, bytearray, memoryview)) and len(data) == len(v2_blob):
                    page_crc_calls += 1
                return orig_crc32(data, *args, **kwargs)

            def forbid(*_a, **_kw):
                raise AssertionError("Eager FP32 MKKV dequantization must NOT run during validation")

            with (
                mock.patch("os.open", side_effect=counting_open),
                mock.patch("hashlib.sha256", side_effect=counting_sha256),
                mock.patch("zlib.crc32", side_effect=counting_crc32),
                mock.patch.object(mk_mkkv, "parse_mkkv", side_effect=forbid),
                mock.patch.object(mk_mkkv, "dequantize_mkkv_tensor", side_effect=forbid),
            ):
                plan, _ = mongrelkv.validate_mongrel_kv_request(req, cfg, arch="gemma4")

            assert plan is not None
            self.assertEqual(page_opens, 1, f"expected exactly 1 open of page file, got {page_opens}")
            self.assertEqual(page_sha_calls, 1, f"expected exactly 1 full-page SHA-256 pass, got {page_sha_calls}")
            self.assertEqual(page_crc_calls, 1, f"expected exactly 1 full-page CRC32 pass, got {page_crc_calls}")
            self.assertEqual(plan.page_sha256, exp_sha)
            self.assertEqual(plan.page_crc32, exp_crc)
            self.assertEqual(plan.fmt, "MKKV")
            self.assertEqual(plan.n_tokens, 8)
            self.assertTrue(plan.is_sparse_global_only)
            self.assertEqual(plan.raw_bytes, v2_blob)

            # Inline page_b64 must also bypass FP32 dequantization
            inline_cfg = mongrelkv.MongrelKvConfig(allow_inline=True)
            inline_req = {
                "mongrel_kv": {
                    "page_b64": base64.b64encode(v2_blob).decode("ascii"),
                    "sha256": exp_sha,
                    "crc32": exp_crc,
                }
            }
            with (
                mock.patch.object(mk_mkkv, "parse_mkkv", side_effect=forbid),
                mock.patch.object(mk_mkkv, "dequantize_mkkv_tensor", side_effect=forbid),
            ):
                plan_in, _ = mongrelkv.validate_mongrel_kv_request(inline_req, inline_cfg, arch="gemma4")
            assert plan_in is not None
            self.assertEqual(plan_in.page_sha256, exp_sha)
            self.assertEqual(plan_in.page_crc32, exp_crc)

    def test_fast_mkkv_raw_validation_negative_cases(self) -> None:
        """Verify zero-dequant raw MKKV validation rejects every malformed / non-finite / non-canonical payload."""
        from mongrelkv import mkkv as mk_mkkv

        rng = np.random.default_rng(11)
        layers_kv = {
            lid: (
                (rng.standard_normal((2, 4, 512), dtype=np.float32) * 0.25).astype(np.float32),
                (rng.standard_normal((2, 4, 512), dtype=np.float32) * 0.25).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        v1_bf16 = mk_mkkv.encode_mkkv_v1(
            scope="fa_5_11_17_23", quant=mk_mkkv.KvQuantKind.BF16, n_tokens=2, layers_kv=layers_kv, n_kv_heads=4
        )
        v2_mixed = mk_mkkv.encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=layers_kv,
            layer_quants={
                5: mk_mkkv.KvQuantKind.BF16,
                11: mk_mkkv.KvQuantKind.INT8_G32,
                17: mk_mkkv.KvQuantKind.INT4_G32,
                23: mk_mkkv.KvQuantKind.INT8_G32,
            },
            n_kv_heads=4,
        )
        cfg = mongrelkv.MongrelKvConfig(allow_inline=True)

        def assert_rejects(blob: bytes, label: str) -> None:
            with self.assertRaises(RequestError, msg=f"must reject {label}"):
                mongrelkv.validate_mongrel_kv_request(
                    {"mongrel_kv": {"page_b64": base64.b64encode(blob).decode("ascii")}},
                    cfg,
                    arch="gemma4",
                )

        # 1. BF16 NaN (0x7FC0) and +Inf (0x7F80) in first layer payload (after 20B hdr + 24B v1 desc = offset 44)
        for hi_byte, lo_byte, lbl in ((0x7F, 0xC0, "BF16 NaN"), (0x7F, 0x80, "BF16 +Inf")):
            b = bytearray(v1_bf16)
            b[44] = lo_byte
            b[45] = hi_byte
            assert_rejects(bytes(b), lbl)

        # 2. Non-zero header flags (bytes 18..20)
        b_flags = bytearray(v1_bf16)
        b_flags[18] = 1
        assert_rejects(bytes(b_flags), "non-zero MKKV flags")

        # 3. Trailing garbage byte
        assert_rejects(v1_bf16 + b"\x00", "trailing byte")

        # 4. v2 reserved byte non-zero (layer 0 desc at offset 20, reserved0 at offset 26)
        b_res = bytearray(v2_mixed)
        b_res[26] = 1
        assert_rejects(bytes(b_res), "v2 non-zero reserved0")

        # 5. Locate layer 1 (INT8_G32) and layer 2 (INT4_G32) offsets in v2_mixed
        # Layer 0 (BF16): 24B desc + 2*(2*4*512*2) = 24 + 16384 = 16408
        l1_off = 20 + 24 + 2 * (2 * 4 * 512 * 2)
        l1_k_off = l1_off + 24
        l1_ks_off = l1_k_off + 2 * (2 * 4 * 512)
        # 5a. INT8_G32 non-canonical -128
        b_i8 = bytearray(v2_mixed)
        b_i8[l1_k_off] = 0x80
        assert_rejects(bytes(b_i8), "INT8_G32 -128")
        # 5b. INT8_G32 negative FP16 scale
        b_neg = bytearray(v2_mixed)
        b_neg[l1_ks_off + 1] |= 0x80
        assert_rejects(bytes(b_neg), "INT8_G32 negative FP16 scale")
        # 5c. INT8_G32 NaN FP16 scale
        b_nan = bytearray(v2_mixed)
        b_nan[l1_ks_off] = 0x00
        b_nan[l1_ks_off + 1] = 0x7E
        assert_rejects(bytes(b_nan), "INT8_G32 NaN FP16 scale")
        # 5d. INT8_G32 zero scale with non-zero quant element
        b_zs = bytearray(v2_mixed)
        b_zs[l1_ks_off] = 0x00
        b_zs[l1_ks_off + 1] = 0x00
        b_zs[l1_k_off] = 0x05
        assert_rejects(bytes(b_zs), "INT8_G32 zero scale with non-zero quant")

        # 6. Layer 2 (INT4_G32): NaN/Inf FP16 scale
        l2_off = l1_ks_off + 2 * ((2 * 4 * 512 // 32) * 2)
        l2_ks_off = l2_off + 24 + 2 * (2 * 4 * 512 // 2)
        b_i4 = bytearray(v2_mixed)
        b_i4[l2_ks_off] = 0x00
        b_i4[l2_ks_off + 1] = 0x7C  # +Inf
        assert_rejects(bytes(b_i4), "INT4_G32 Inf FP16 scale")

        # 7. CRC32 mismatch on valid MKKV fails closed
        with self.assertRaises(RequestError, msg="must reject wrong crc32"):
            mongrelkv.validate_mongrel_kv_request(
                {
                    "mongrel_kv": {
                        "page_b64": base64.b64encode(v1_bf16).decode("ascii"),
                        "crc32": "00000000",
                    }
                },
                cfg,
                arch="gemma4",
            )

        # 8. Empty 0-byte disk page fails closed cleanly
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "empty.mkkv").write_bytes(b"")
            with self.assertRaises(RequestError, msg="must reject 0-byte page file"):
                mongrelkv.validate_mongrel_kv_request(
                    {"mongrel_kv": {"page_path": "empty.mkkv"}},
                    mongrelkv.MongrelKvConfig(allowed_dirs=(td,)),
                    arch="gemma4",
                )

        # 9. scope_id = 8 ("generic_global") for Gemma 4 30L, 60L, E2B + negative cases
        import struct

        def _mk_scope8(ver: int, nkv: int, ntok: int, lids: list[int], hd: int, v1_glob: int = 1) -> bytes:
            out = bytearray()
            out.extend(struct.pack("<4sHBBHHIHH", b"MKKV", ver, 8, 0 if ver == 1 else 0xFF, 0, nkv, ntok, len(lids), 0))
            dlen = ntok * nkv * hd * 2
            payload = b"\x80\x3f" * (dlen // 2)
            for lid in lids:
                if ver == 1:
                    out.extend(struct.pack("<HHBBIIII", lid, hd, v1_glob, 0, dlen, dlen, 0, 0))
                else:
                    out.extend(struct.pack("<HHBBBBIIII", lid, hd, 1, 0, 0, 0, dlen, dlen, 0, 0))
                out.extend(payload)
                out.extend(payload)
            return bytes(out)

        for ver, nkv, lids in (
            (2, 2, [5, 11, 17, 23, 29]),
            (1, 4, [5, 11, 17, 23, 29, 35, 41, 47, 53, 59]),
            (2, 1, [4, 9, 14]),
        ):
            wire = _mk_scope8(ver, nkv, 2, lids, 512)
            plan, _salt = mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_b64": base64.b64encode(wire).decode("ascii"), "pos_offset": 8}},
                cfg,
                arch="gemma4",
            )
            self.assertEqual(plan.fmt, "MKKV")
        for bad, label in (
            (_mk_scope8(2, 2, 1, [11, 5], 64), "non-ascending scope_id=8"),
            (_mk_scope8(1, 2, 1, [5, 11], 64, v1_glob=0), "v1 is_global=0 scope_id=8"),
            (_mk_scope8(2, 2, 1, [], 64), "empty n_layers=0 scope_id=8"),
            (_mk_scope8(2, 2, 1, list(range(65)), 64), "n_layers=65 scope_id=8"),
        ):
            assert_rejects(bad, label)

    def test_wave2_caching_zero_mhsp_dequant_and_toctou_safety(self) -> None:
        """Verify MHSP zero-FP32-dequant, single HMAC/FP load, TOCTOU-safe digest cache, opt-in immutable cache, and scope_id=8 mixed quant."""
        import hashlib
        import struct
        from unittest import mock
        import zlib
        from mongrelkv import security as mk_sec

        # 1. MHSP validation must NOT dequantize recurrent states or hybrid KV tensors to FP32!
        cfg_conf = mongrelkv.MongrelKvConfig(allowed_dirs=(str(self.conf),))
        def forbid_dequant(*_a, **_kw):
            raise AssertionError("Eager FP32 MHSP dequantization must NOT run during validation")

        mhsp_paths = [p.relative_to(self.conf).as_posix() for p in sorted((self.conf / "positive").glob("mhsp_*.mhsp"))]
        self.assertTrue(mhsp_paths, "expected MHSP positive fixtures")
        with (
            mock.patch.object(mk_sec, "dequantize_recurrent_state", side_effect=forbid_dequant),
            mock.patch.object(mk_sec, "decode_hybrid_kv_tensor", side_effect=forbid_dequant),
        ):
            for rel_p in mhsp_paths:
                plan, salt = mongrelkv.validate_mongrel_kv_request(
                    {"mongrel_kv": {"page_path": rel_p}},
                    cfg_conf,
                    arch="qwen4",
                )
                assert plan is not None
                self.assertEqual(plan.fmt, "MHSP")
                self.assertTrue(salt.startswith("mongrelkv:"))

        # 2. Single HMAC & base_fingerprint file read per MongrelKvConfig + digest cache hit skipping HMAC/JSON
        tmp_dir = Path(tempfile.mkdtemp(prefix="yskn_mk_w2_"))
        self.addCleanup(shutil.rmtree, tmp_dir, True)
        vectors = json.loads((self.conf / "vectors.json").read_text(encoding="utf-8"))
        bb = vectors["security"]["bound_bundle"]
        hmac_file = tmp_dir / "w2_hmac.key"
        hmac_file.write_text(bb["hmac_key_utf8"] + "\n", encoding="utf-8")
        os.chmod(hmac_file, 0o600)
        cfg_bound = mongrelkv.MongrelKvConfig(
            allowed_dirs=(str(self.conf),),
            hmac_key_file=str(hmac_file),
            base_fingerprint_path=str(self.conf / bb["base_fingerprint_path"]),
        )
        bound_sys = "You are a concise, faithful assistant answering from memory."
        req_bound = {
            "mongrel_kv": {
                "page_path": bb["page_path"],
                "manifest_path": bb["manifest_path"],
                "system_prompt_sha256": bb["expected_system_prompt_sha256"],
                "runtime_oscar_rv_folded": bb["expected_is_oscar_rv_folded"],
                "crc32": bb["expected_crc32_hex"],
                "sha256": bb["expected_page_sha256"],
            }
        }
        plan1, salt1 = mongrelkv.validate_mongrel_kv_request(
            req_bound, cfg_bound, messages=[{"role": "system", "content": bound_sys}], arch="gemma4"
        )
        assert plan1 is not None
        st1 = cfg_bound.cache_stats()
        self.assertEqual(st1["hmac_loads"], 1)
        self.assertEqual(st1["base_fp_loads"], 1)
        self.assertEqual(st1["digest_misses"], 1)
        self.assertEqual(st1["digest_hits"], 0)

        with (
            mock.patch.object(mk_sec, "verify_manifest_hmac", side_effect=AssertionError("HMAC should be skipped on digest hit")),
            mock.patch.object(mk_sec, "parse_strict_json_object", side_effect=AssertionError("JSON parse should be skipped on digest hit")),
        ):
            plan2, salt2 = mongrelkv.validate_mongrel_kv_request(
                req_bound, cfg_bound, messages=[{"role": "system", "content": bound_sys}], arch="gemma4"
            )
        assert plan2 is not None
        self.assertEqual(salt1, salt2)
        st2 = cfg_bound.cache_stats()
        self.assertEqual(st2["hmac_loads"], 1)
        self.assertEqual(st2["base_fp_loads"], 1)
        self.assertEqual(st2["digest_hits"], 1)
        # Tampered system prompt STILL fails closed on digest hit!
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_path": bb["page_path"], "manifest_path": bb["manifest_path"]}},
                cfg_bound,
                messages=[{"role": "system", "content": "tampered"}],
                arch="gemma4",
            )

        # 3. Same-mtime, same-size in-place tamper MUST MISS default digest cache and FAIL CLOSED!
        d_mut = tmp_dir / "mutable_dir"
        d_mut.mkdir()
        src_bytes = (self.conf / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()
        p_mut = d_mut / "live.mkkv"
        p_mut.write_bytes(src_bytes)
        mf_mut = d_mut / "live.manifest.json"
        mf_obj = {
            "memory_id": 1, "revision_id": 1, "parent_id": None, "lineage_id": 1,
            "principal_scope": [1, 1], "policy_generation": 1, "transaction_generation": 1,
            "valid_from_ts": 1, "valid_to_ts": 0, "content_hash": "", "source_byte_ranges": [[0, 1]],
            "tokenizer_fingerprint": "tok", "token_ids": [1], "byte_token_map": [[0, 0]],
            "embedder_fingerprint": "none", "representation_kind": "mongrel_kv",
            "model_fingerprint": "mod", "adapter_fingerprint": None,
            "layer_set": [5, 11, 17, 23], "shape": [4, 4, 2],
            "dtype": "mixed_v2", "quantization": "mixed_v2",
            "position_contract": "rope_delta", "payload_reference": "live.mkkv", "checksum": "",
            "enable_thinking": False,
        }
        mf_mut.write_text(json.dumps(mf_obj), encoding="utf-8")
        cfg_mut = mongrelkv.MongrelKvConfig(allowed_dirs=(str(d_mut),))
        self.assertFalse(cfg_mut.immutable_page_cache)

        p_ok1, _ = mongrelkv.validate_mongrel_kv_request({"mongrel_kv": {"page_path": "live.mkkv"}}, cfg_mut, arch="gemma4")
        p_ok2, _ = mongrelkv.validate_mongrel_kv_request({"mongrel_kv": {"page_path": "live.mkkv"}}, cfg_mut, arch="gemma4")
        assert p_ok1 is not None and p_ok2 is not None
        self.assertEqual(cfg_mut.cache_stats()["digest_hits"], 1)

        # In-place overwrite with IDENTICAL byte length AND IDENTICAL mtime containing corrupt header flags
        orig_st = p_mut.stat()
        corrupt = bytearray(src_bytes)
        corrupt[18] = 1  # non-zero flags
        self.assertEqual(len(corrupt), len(src_bytes))
        p_mut.write_bytes(bytes(corrupt))
        os.utime(p_mut, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
        with self.assertRaises(RequestError, msg="same-mtime/same-size tamper MUST miss digest cache and fail closed"):
            mongrelkv.validate_mongrel_kv_request({"mongrel_kv": {"page_path": "live.mkkv"}}, cfg_mut, arch="gemma4")

        # Restore page, then tamper manifest in-place with identical mtime to expired valid_to_ts=1000
        p_mut.write_bytes(src_bytes)
        os.utime(p_mut, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
        orig_mf_st = mf_mut.stat()
        mf_exp = dict(mf_obj, valid_to_ts=1000)
        mf_mut.write_text(json.dumps(mf_exp), encoding="utf-8")
        os.utime(mf_mut, ns=(orig_mf_st.st_atime_ns, orig_mf_st.st_mtime_ns))
        with self.assertRaises(RequestError, msg="same-mtime expired manifest MUST miss digest cache and fail closed"):
            mongrelkv.validate_mongrel_kv_request({"mongrel_kv": {"page_path": "live.mkkv"}}, cfg_mut, arch="gemma4")
        mf_mut.write_text(json.dumps(mf_obj), encoding="utf-8")

        # 4. Opt-in immutable path cache: skips disk on repeat, isolates tenants, re-checks CRC32, respects invalidate_caches()
        cfg_imm = mongrelkv.MongrelKvConfig(
            allowed_dirs=(str(d_mut),),
            immutable_page_cache=True,
            immutable_page_cache_max_entries=2,
        )
        exp_crc = f"{zlib.crc32(src_bytes) & 0xFFFFFFFF:08x}"
        plan_i1, _ = mongrelkv.validate_mongrel_kv_request(
            {"mongrel_kv": {"page_path": "live.mkkv", "tenant_id": "t1", "crc32": exp_crc}},
            cfg_imm,
            arch="gemma4",
        )
        assert plan_i1 is not None
        self.assertEqual(cfg_imm.cache_stats()["immutable_misses"], 1)

        # Delete file from disk -> same tenant MUST hit immutable cache with zero opens!
        p_mut.unlink()
        with mock.patch("os.open", side_effect=AssertionError("immutable cache hit must not open disk files")):
            plan_i2, _ = mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_path": "live.mkkv", "tenant_id": "t1", "crc32": exp_crc}},
                cfg_imm,
                arch="gemma4",
            )
        assert plan_i2 is not None
        self.assertEqual(cfg_imm.cache_stats()["immutable_hits"], 1)
        # Wrong CRC32 MUST STILL fail closed on immutable cache hit!
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_path": "live.mkkv", "tenant_id": "t1", "crc32": "00000000"}},
                cfg_imm,
                arch="gemma4",
            )
        # Different tenant_id MUST MISS immutable cache (and fail because file was unlinked)!
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_path": "live.mkkv", "tenant_id": "t2"}},
                cfg_imm,
                arch="gemma4",
            )
        # invalidate_caches() clears immutable cache so t1 now misses disk!
        cfg_imm.invalidate_caches()
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_path": "live.mkkv", "tenant_id": "t1"}},
                cfg_imm,
                arch="gemma4",
            )

        # 5. scope_id=8 mixed-quant v2 (BF16 + INT8_G32 + INT4_G32) validation + digest cache hit
        nkv, ntok, hd = 2, 2, 64
        nel = ntok * nkv * hd
        s8 = bytearray(struct.pack("<4sHBBHHIHH", b"MKKV", 2, 8, 0xFF, 0, nkv, ntok, 3, 0))
        for lid, qid in ((5, 1), (17, 2), (29, 3)):
            lgs = 0 if qid == 1 else 32
            dlen = nel * 2 if qid == 1 else (nel if qid == 2 else nel // 2)
            slen = 0 if qid == 1 else (nel // 32) * 2
            s8.extend(struct.pack("<HHBBBBIIII", lid, hd, qid, lgs, 0, 0, dlen, dlen, slen, slen))
            if qid == 1:
                s8.extend(b"\x80\x3e" * (dlen))
            else:
                s8.extend(b"\x11" * (dlen * 2))
                s8.extend(b"\x00\x38" * (slen))
        s8_b64 = base64.b64encode(bytes(s8)).decode("ascii")
        cfg_s8 = mongrelkv.MongrelKvConfig(allow_inline=True)
        ps8_1, ss8_1 = mongrelkv.validate_mongrel_kv_request(
            {"mongrel_kv": {"page_b64": s8_b64, "pos_offset": 8}}, cfg_s8, arch="gemma4"
        )
        ps8_2, ss8_2 = mongrelkv.validate_mongrel_kv_request(
            {"mongrel_kv": {"page_b64": s8_b64, "pos_offset": 8}}, cfg_s8, arch="gemma4"
        )
        assert ps8_1 is not None and ps8_2 is not None
        self.assertEqual(ss8_1, ss8_2)
        self.assertEqual(ps8_1.page_sha256, hashlib.sha256(bytes(s8)).hexdigest())
        self.assertEqual(cfg_s8.cache_stats()["digest_hits"], 1)


if __name__ == "__main__":
    unittest.main()

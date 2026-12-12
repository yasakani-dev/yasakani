# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Record the raw token ids of one Qwen4 chat completion over real HTTP.

``http_trace(engine, runner, body)`` serves one non-streaming ``POST /v1/chat/completions`` on an ephemeral
loopback ``SingleServer`` (``ApiState`` + ``configure_server_config`` + ``make_handler``, as in
``python/tests/test_qwen4_pkg.py``) against the caller's already-open engine/runner from ``qwen4_cli.open_stack``,
capturing on the engine instance (before parsing/OpenCC) the prompt ids, the prefill first token, every
``step_draft`` emission, every single ``step`` token and each draft round's actual width (``n_drafted``).  The
instance is restored on success and failure; neither engine nor runner is closed. Tool schemas are passed
through unchanged and never executed. Streaming, images, constrained formats and non-greedy sampling are
rejected, as is any trace a logits/constrained/vision dispatch, unrequested cached prefill or a suppressed greedy token
makes incomplete (cross-checked against response usage counts, allowing a final EOS the count excludes).
Text only, single turn, one POST.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from typing import Any, cast


def _ids(seq: Any) -> list[int]:
    return [int(x) for x in seq]


def _clean_body(body: Any, seed: int) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise TypeError("http_trace: body must be a dict")
    b = dict(body)
    for key in ("stream", "response_format", "functions", "function_call", "logprobs", "audio", "modalities"):
        if b.get(key):
            raise ValueError(f"http_trace: {key!r} is not supported (no streaming or constrained formats)")
    if b.get("n") not in (None, 1):
        raise ValueError("http_trace: n must be 1")
    if b.get("tool_choice") not in (None, "auto"):
        raise ValueError("http_trace: only automatic tool choice is supported")
    temp = b.get("temperature", 0.0)
    if temp is not None and float(temp) != 0.0:
        raise ValueError("http_trace: only greedy decoding (temperature 0) is supported")
    b["temperature"] = 0.0
    b["seed"] = int(seed)
    mt = b.get("max_tokens")
    if mt is not None and (isinstance(mt, bool) or int(mt) < 1):
        raise ValueError("http_trace: max_tokens must be >= 1")
    msgs = b.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("http_trace: messages must be a non-empty list")
    for m in msgs:
        if (
            not isinstance(m, dict)
            or not isinstance(m.get("role"), str)
            or not m["role"]
            or not isinstance(m.get("content"), str)
        ):
            raise ValueError("http_trace: every message needs a role and string content (text only)")
    return b


def http_trace(
    engine: Any, runner: Any, body: dict[str, Any], *, seed: int = 42, allow_cached: bool = False
) -> dict[str, Any]:
    """Trace one greedy text completion via a real loopback HTTP POST at the engine.

    ``engine`` is the shared ``Qwen4Engine`` from ``qwen4_cli.open_stack`` (an adapter is unwrapped); ``runner`` is its
    ``Qwen4Runner``; neither is closed.  ``seed`` replaces any ``seed`` in ``body``.  Returns ids/response/widths/wall.
    """
    from yasakani.qwen4_runner import configure_server_config
    from yasakani.server import ApiState, ServerConfig, SingleServer, make_handler

    req = _clean_body(body, seed)
    raw = getattr(engine, "raw_engine", engine)
    sup_raw: Any = getattr(raw, "_suppress_set", None)
    sup = {int(x) for x in cast(Any, sup_raw)} if isinstance(sup_raw, (set, frozenset)) else set()
    unsupported = (
        "read_prompt_multimodal",
        "prefill_multimodal",
        "prefill_logits",
        "step_logits",
        "generate_batch",
        "get_logits",
    )
    cap: dict[str, Any] = {"prompt": None, "out": [], "widths": [], "cached": 0, "unsupported": [], "resampled": False}
    box = {"in_prefill": 0}
    saved: list[tuple[str, bool, Any]] = []

    def _wrap(name: str, make: Any) -> None:
        if not hasattr(raw, name):
            return
        saved.append((name, name in vars(raw), vars(raw).get(name)))
        setattr(raw, name, make(getattr(raw, name)))

    def _restore() -> None:
        try:
            cur = vars(raw)
        except TypeError:
            return
        for name, had, val in reversed(saved):
            if had:
                setattr(raw, name, val)
            else:
                cur.pop(name, None)

    def _first(tok: Any) -> None:
        t = int(tok)
        cap["out"].append(t)
        if t in sup:
            cap["resampled"] = True

    def _make(kind: str, orig: Any) -> Any:
        def w(*a: Any, **k: Any) -> Any:
            if kind in unsupported:
                cap["unsupported"].append(kind)
            if kind in ("read_prompt", "prefill") and not box["in_prefill"] and cap["prompt"] is not None:
                cap["unsupported"].append("multiple prefills")
            if kind == "read_prompt":
                box["in_prefill"] += 1
            try:
                res = orig(*a, **k)
            finally:
                if kind == "read_prompt":
                    box["in_prefill"] -= 1
            if kind == "read_prompt":
                if cap["prompt"] is None:
                    cap["prompt"] = _ids(a[0])
                    cap["cached"] = int(res[1]) if len(res) > 1 else 0
                _first(res[0])
            elif kind == "prefill":
                if not box["in_prefill"]:
                    if cap["prompt"] is None:
                        cap["prompt"] = _ids(a[0])
                    _first(res)
            elif kind == "step":
                _first(res)
            elif kind == "step_draft":
                cap["out"].extend(int(x) for x in res[0])
                cap["widths"].append(int(res[1]))
            return res

        return w

    httpd: Any = None
    th: Any = None
    try:
        for _name in ("read_prompt", "prefill", "step", "step_draft", *unsupported):
            _wrap(_name, lambda orig, _n=_name: _make(_n, orig))
        model_id = req.get("model") or getattr(runner, "model_id", None) or "qwen4-35b-a3b"
        cfg = ServerConfig(host="127.0.0.1", port=0, model_id=str(model_id), qwen4=True, default_seed=seed)
        configure_server_config(cfg)
        state = ApiState(cfg)
        state.runner = runner
        httpd = SingleServer(("127.0.0.1", 0), make_handler(state))
        port = int(httpd.server_address[1])
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        payload = json.dumps(req, ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        t0 = time.perf_counter()
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=payload,
                headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            raw_body, status = resp.read(), resp.status
        finally:
            conn.close()
        wall = time.perf_counter() - t0
        if status != 200:
            raise RuntimeError(f"http_trace: POST /v1/chat/completions -> HTTP {status}: {raw_body[:400]!r}")
        response = json.loads(raw_body.decode("utf-8"))
        if not isinstance(response, dict):
            raise TypeError("http_trace: response is not a JSON object")
        if cap["unsupported"]:
            raise RuntimeError(
                "http_trace: unsupported dispatch (incomplete trace): " + ", ".join(sorted(set(cap["unsupported"])))
            )
        if not cap["prompt"]:
            raise RuntimeError("http_trace: incomplete trace (no prefill captured)")
        if not cap["out"]:
            raise RuntimeError("http_trace: incomplete trace (no generated tokens captured)")
        if cap["cached"] > 0 and not allow_cached:
            raise RuntimeError(f"http_trace: prefill reused {cap['cached']} cached tokens; a fresh prefill is required")
        if allow_cached and not 0 < cap["cached"] < len(cap["prompt"]):
            raise RuntimeError("http_trace: primer did not produce a partial cache hit")
        if cap["resampled"]:
            raise RuntimeError(
                "http_trace: a greedy token is suppressed, so the sampler resampled it from logits (incomplete trace)"
            )
        usage = response.get("usage") or {}
        if usage.get("prompt_tokens") is not None and int(usage["prompt_tokens"]) != len(cap["prompt"]):
            raise RuntimeError(
                f"http_trace: incomplete trace (prompt_tokens={usage['prompt_tokens']} != captured {len(cap['prompt'])})"
            )
        if usage.get("completion_tokens") is not None:
            ct = int(usage["completion_tokens"])
            eos_raw: Any = (
                getattr(runner, "eos_ids", None) or getattr(engine, "eos_ids", None) or getattr(raw, "eos_ids", None)
            )
            eos_excluded = (
                ct == len(cap["out"]) - 1 and bool(eos_raw) and cap["out"][-1] in {int(x) for x in cast(Any, eos_raw)}
            )
            if ct != len(cap["out"]) and not eos_excluded:
                raise RuntimeError(
                    f"http_trace: incomplete trace (completion_tokens={ct} != captured {len(cap['out'])})"
                )
        return {
            "prompt_ids": list(cap["prompt"]),
            "cached": cap["cached"],
            "output_ids": list(cap["out"]),
            "response": response,
            "draft_widths": list(cap["widths"]),
            "wall_s": float(wall),
        }
    finally:
        try:
            if th is not None and th.is_alive():
                httpd.shutdown()
                th.join()
            if httpd is not None:
                httpd.server_close()
        finally:
            _restore()

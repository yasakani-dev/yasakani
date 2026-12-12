# SPDX-License-Identifier: Apache-2.0
"""Compare greedy DFlash2 with a real loopback chat request. Never execute tools."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
from typing import Any

from .qwen4_http_trace import http_trace
from .qwen4_tool_pairs import summarize


def first_difference(native, http):
    """Zero-based, with null on the side that ended first."""
    for i, (left, right) in enumerate(zip_longest(native, http)):
        if left != right:
            return {"index": i, "native": left, "http": right}
    return None


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def direct(engine, fmt, body, *, split=0) -> dict[str, Any]:
    from yasakani.qwen4_tokenizer import Qwen4OutputStream

    ids, thinking = fmt.prompt(body["messages"], tools=body["tools"], reasoning_effort=body["reasoning_effort"])
    engine.reset()
    engine.set_sampling(temperature=0.0, seed=body["seed"])
    if split:
        engine.prefill(ids[:split])
        ids_tail = ids[split:]
    else:
        ids_tail = ids
    out = [int(engine.prefill(ids_tail))]
    widths = []
    while out[-1] not in fmt.eos_ids and len(out) < body["max_tokens"]:
        left = body["max_tokens"] - len(out)
        if left == 1:
            out.append(int(engine.step(out[-1])))
            break
        emitted, proposed, _, stopped = engine.step_draft(out[-1], max_draft=min(7, left - 1), stop_ids=fmt.eos_ids)
        if not emitted or len(emitted) > left:
            raise RuntimeError("invalid DFlash2 burst")
        widths.append(int(proposed))
        out.extend(int(t) for t in emitted)
        if stopped:
            break
    stream = Qwen4OutputStream(fmt.tok, thinking, tools=body["tools"])
    calls = [v for k, v in stream.feed(out, final=True) if k == "tool_call"]
    return {
        "prompt_ids": ids.tolist(),
        "output_ids": out,
        "draft_widths": widths,
        "calls": calls,
        "eos": out[-1] in fmt.eos_ids,
    }


def request_body(model, case, args):
    return {
        "model": model,
        "messages": case["messages"],
        "tools": case["tools"],
        "reasoning_effort": case["effort"],
        "max_tokens": args.limit,
        "temperature": 0.0,
        "seed": args.seed,
        "stream": False,
    }


def measure(engine, fmt, runner, model, case, args, *, primer=None):
    body = request_body(model, case, args)
    native = direct(engine, fmt, body) if args.order == "native-first" else None
    engine.reset()
    if primer is not None:
        http_trace(engine, runner, request_body(model, primer, args), seed=args.seed)
        wire = http_trace(engine, runner, body, seed=args.seed, allow_cached=True)
    else:
        wire = http_trace(engine, runner, body, seed=args.seed)
    choice = wire["response"]["choices"][0]
    calls = []
    for item in choice["message"].get("tool_calls") or []:
        func = item["function"]
        calls.append({"name": func["name"], "arguments": json.loads(func["arguments"])})
    row = {
        "label": args.label,
        "trial": args.trial,
        "id": case["id"],
        "elapsed_s": wire["wall_s"],
        "cached_tokens": wire["cached"],
        "expected": case["expected"],
        "calls": calls,
        "finish_reason": choice["finish_reason"],
        "prompt_sha256": digest(wire["prompt_ids"]),
        "output_sha256": digest(wire["output_ids"]),
    }
    if args.order == "http-only":
        return row, None
    if native is None:
        native = direct(engine, fmt, body)
    report: dict[str, Any] = {
        "id": case["id"],
        "trial": args.trial,
        "label": args.label,
        "order": args.order,
        "native_calls": native["calls"],
        "native_eos": native["eos"],
        "http_calls": calls,
        "http_finish": row["finish_reason"],
        "native_output_sha256": digest(native["output_ids"]),
        "http_output_sha256": row["output_sha256"],
    }
    for field in ("prompt_ids", "output_ids", "draft_widths"):
        a, b = native[field], wire[field]
        report[field] = {"native": len(a), "http": len(b), "first_difference": first_difference(a, b)}
    if primer is not None:
        split = wire["cached"]
        report["primer"] = primer["id"]
        report["cached"] = split
        if native["prompt_ids"] == wire["prompt_ids"] and 0 < split < len(wire["prompt_ids"]):
            # Same partition as the live hit, but no state from a different request.
            fresh = direct(engine, fmt, body, split=split)
            report["split"] = {
                "calls": fresh["calls"],
                "eos": fresh["eos"],
                "output_sha256": digest(fresh["output_ids"]),
                "matches_http": fresh["output_ids"] == wire["output_ids"],
            }
    return row, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--compare", nargs="+", type=Path, help="compare two labels across JSONL result files")
    modes.add_argument("--cases", type=Path, help="synthetic tool cases (JSONL); remaining flags go to serve")
    parser.add_argument("--output", type=Path, help="new HTTP measurements JSONL; arguments may contain text")
    parser.add_argument("--order", choices=("native-first", "http-first", "http-only"), default="native-first")
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--label")
    parser.add_argument("--limit", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prime", help="reserve this case ID as an untimed prefix primer before each HTTP request")
    opts, extra = parser.parse_known_args()
    if opts.compare:
        if extra:
            parser.error("unexpected arguments in compare mode")
        rows = [json.loads(s) for path in opts.compare for s in path.read_text(encoding="utf-8").splitlines()]
        print(json.dumps(summarize(rows), indent=2))
        return
    if not opts.label or not opts.output or opts.limit < 1 or opts.trial < 1:
        parser.error("provide --label and --output; --limit and --trial must be positive")
    cases = [json.loads(s) for s in opts.cases.read_text(encoding="utf-8").splitlines()]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        parser.error("provide nonempty cases with unique IDs")
    primer = None
    if opts.prime is not None:
        primer = next((c for c in cases if c["id"] == opts.prime), None)
        if primer is None or len(cases) < 2:
            parser.error("--prime requires an existing primer and another case")
        cases.remove(primer)

    from yasakani import cli, qwen4_cli
    from yasakani.qwen4_native import DRAFT_DFLASH2

    args = cli.build_parser().parse_args(["serve", *extra])
    args.qwen4_model_dir = args.model_dir
    info, engine, fmt, runner, _ = qwen4_cli.open_stack(args, warm=False)
    try:
        if engine.draft_mode != DRAFT_DFLASH2 or engine.draft_block_size != 8:
            raise RuntimeError("requires a Qwen4 DFlash2 block-8 draft")
        with opts.output.open("x", encoding="utf-8") as output:
            for case in cases:
                row, report = measure(engine, fmt, runner, info["model_id"], case, opts, primer=primer)
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                if report is not None:
                    print(json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        runner.close()
        engine.close()


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Pair-compare local Qwen4 tool-call benchmark rows; stdlib only, no I/O.
Rows: dicts with exactly label, trial, id, elapsed_s, cached_tokens, expected, calls,
finish_reason, output_sha256, prompt_sha256. Labels keep first-seen order;
labels[1] is paired against labels[0] (wins = labels[1] median < labels[0],
p95 is nearest-rank). Success needs finish in {"stop", "tool_calls"} and calls
exactly [expected]; anything else is a failure. Raises ValueError if invalid.
"""

import json
import math
import re
from statistics import median

_FIELDS = frozenset(
    {
        "label",
        "trial",
        "id",
        "elapsed_s",
        "cached_tokens",
        "expected",
        "calls",
        "finish_reason",
        "output_sha256",
        "prompt_sha256",
    }
)
_HASH = re.compile(r"[0-9a-fA-F]{64}")
_DONE = frozenset({"stop", "tool_calls"})


def _canon(value):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"arguments must be strict JSON values: {exc}") from exc


def _call(call):
    if (
        not isinstance(call, dict)
        or set(call) != {"name", "arguments"}
        or not isinstance(call["name"], str)
        or not call["name"]
        or not isinstance(call["arguments"], dict)
        or not all(isinstance(k, str) for k in call["arguments"])
    ):
        raise ValueError("tool call must be {name: non-empty str, arguments: str-keyed dict}")
    return (call["name"], _canon(call["arguments"]))


def _p95(values):
    return sorted(values)[max(0, math.ceil(0.95 * len(values)) - 1)]


def summarize(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("rows must not be empty")
    labels, durations = [], {}
    data, prompt_of, expected_of, outputs, trials_of, cached = {}, {}, {}, {}, {}, {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != _FIELDS:
            raise ValueError(f"row must have exactly the fields {sorted(_FIELDS)}")
        label, pid, trial, finish = row["label"], row["id"], row["trial"], row["finish_reason"]
        if (
            not isinstance(label, str)
            or not label
            or not isinstance(pid, str)
            or not pid
            or not isinstance(finish, str)
        ):
            raise ValueError("label/id must be non-empty strings; finish_reason must be a string")
        if type(trial) is not int or trial < 1:
            raise ValueError("trial must be an int >= 1")
        hit = row["cached_tokens"]
        if type(hit) is not int or hit < 0 or cached.setdefault(pid, hit) != hit:
            raise ValueError(f"invalid or inconsistent cached_tokens for id {pid!r}")
        elapsed = row["elapsed_s"]
        if (
            isinstance(elapsed, bool)
            or not isinstance(elapsed, (int, float))
            or not math.isfinite(elapsed)
            or elapsed <= 0
        ):
            raise ValueError("elapsed_s must be a positive finite number")
        elapsed = float(elapsed)
        hashes = {}
        for field in ("output_sha256", "prompt_sha256"):
            if not isinstance(row[field], str) or not _HASH.fullmatch(row[field]):
                raise ValueError(f"{field} must be 64 hex chars")
            hashes[field] = row[field].lower()
        expected = _call(row["expected"])
        if not isinstance(row["calls"], list):
            raise TypeError("calls must be a list of tool calls")
        calls = [_call(call) for call in row["calls"]]
        key = (label, pid, trial)
        if key in data:
            raise ValueError(f"duplicate row for label={label!r} id={pid!r} trial={trial}")
        if (
            prompt_of.setdefault(pid, hashes["prompt_sha256"]) != hashes["prompt_sha256"]
            or expected_of.setdefault(pid, expected) != expected
        ):
            raise ValueError(f"mixed prompt_sha256 or expected call for id {pid!r}")
        if label not in durations:
            durations[label] = []
            labels.append(label)
        complete = finish in _DONE
        reason = (
            None if complete and calls == [expected] else ("incomplete_finish" if not complete else "call_mismatch")
        )
        data[key] = {"elapsed_s": elapsed, "ok": reason is None, "reason": reason}
        outputs.setdefault(pid, set()).add(hashes["output_sha256"])
        trials_of.setdefault((label, pid), set()).add(trial)
        durations[label].append(elapsed)
    if len(labels) != 2:
        raise ValueError(f"expected exactly two labels, got {labels!r}")
    base, cand = labels
    ids = sorted({pid for (_lab, pid, _t) in data})
    if {pid for (lab, pid, _t) in data if lab == base} != {pid for (lab, pid, _t) in data if lab == cand}:
        raise ValueError("both labels must cover exactly the same prompt ids (missing rows)")
    trial_set = trials_of[(base, ids[0])]
    if trial_set != set(range(1, len(trial_set) + 1)) or any(
        trials_of[(lab, pid)] != trial_set for lab in labels for pid in ids
    ):
        raise ValueError("all ids/labels must share the same contiguous trial rounds starting at 1")
    matched = sorted(pid for pid in ids if len(outputs[pid]) == 1)
    trial_list = sorted(trial_set)
    medians = {
        pid: {lab: median([data[(lab, pid, t)]["elapsed_s"] for t in trial_list]) for lab in labels} for pid in ids
    }

    def paired(id_list):
        saved_ms = [(medians[p][base] - medians[p][cand]) * 1000.0 for p in id_list]
        saved_pct = [100.0 * (medians[p][base] - medians[p][cand]) / medians[p][base] for p in id_list]
        return {
            "n": len(id_list),
            "wins": sum(v > 0 for v in saved_ms),
            "ties": sum(v == 0 for v in saved_ms),
            "losses": sum(v < 0 for v in saved_ms),
            "median_saved_ms": median(saved_ms) if saved_ms else None,
            "median_saved_pct": median(saved_pct) if saved_pct else None,
        }

    def correctness(id_list):
        result = {}
        for lab in labels:
            recs = [data[(lab, pid, t)] for pid in id_list for t in trial_list]
            ok = sum(rec["ok"] for rec in recs)
            result[lab] = {
                "success": ok,
                "failures": len(recs) - ok,
                "total": len(recs),
                "success_rate": ok / len(recs) if recs else None,
                "incomplete_finish": sum(r["reason"] == "incomplete_finish" for r in recs),
                "call_mismatch": sum(r["reason"] == "call_mismatch" for r in recs),
            }
        return result

    matched_set = set(matched)
    per_id = {
        pid: {
            "median_s": medians[pid],
            "saved_ms": (medians[pid][base] - medians[pid][cand]) * 1000.0,
            "saved_pct": 100.0 * (medians[pid][base] - medians[pid][cand]) / medians[pid][base],
            "matched_output": pid in matched_set,
            "prompt_sha256": prompt_of[pid],
            "cached_tokens": cached[pid],
        }
        for pid in ids
    }
    return {
        "labels": labels,
        "baseline": base,
        "candidate": cand,
        "trial_count": len(trial_list),
        "ids": ids,
        "matched_output_ids": matched,
        "per_id": per_id,
        "paired": {"all": paired(ids), "matched_output": paired(matched)},
        "durations": {
            lab: {"n": len(durations[lab]), "median_s": median(durations[lab]), "p95_s": _p95(durations[lab])}
            for lab in labels
        },
        "correctness": {"all": correctness(ids), "matched_output": correctness(matched)},
    }

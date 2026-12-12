# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for tools/quality/qwen4_tool_pairs.py."""

from __future__ import annotations

import copy
import importlib.util
import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "tools" / "quality" / "qwen4_tool_pairs.py"
EXPECTED = {"name": "get_weather", "arguments": {"city": "Taipei"}}


def _load():
    spec = importlib.util.spec_from_file_location("yskn_qwen4_tool_pairs", str(MODULE_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _row(
    label,
    trial,
    pid="i1",
    elapsed=1.0,
    output="b" * 64,
    prompt="a" * 64,
    expected=None,
    calls=None,
    finish="tool_calls",
):
    exp = copy.deepcopy(EXPECTED if expected is None else expected)
    return {
        "label": label,
        "trial": trial,
        "id": pid,
        "elapsed_s": elapsed,
        "expected": exp,
        "calls": copy.deepcopy([exp]) if calls is None else calls,
        "finish_reason": finish,
        "output_sha256": output,
        "prompt_sha256": prompt,
        "cached_tokens": 0,
    }


def _grid():
    rows = []
    for label, elapsed in (("base", 1.0), ("fast", 0.5)):
        for pid in ("i1", "i2"):
            for trial in (1, 2):
                rows.append(_row(label, trial, pid, elapsed))
    return rows


class TestQwen4ToolPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load()

    def test_paired_latency_p95_and_matched_subset(self) -> None:
        wrong = {"name": "get_weather", "arguments": {"city": "Kaohsiung"}}
        rows = [
            _row("base", 1, "i1", 0.9),
            _row("fast", 1, "i1", 0.4),
            _row("base", 2, "i1", 1.1),
            _row("fast", 2, "i1", 0.6),
            _row("base", 1, "i2", 2, output="c" * 64),
            _row("fast", 1, "i2", 2, output="d" * 64, calls=[wrong]),
            _row("base", 2, "i2", 2.0, output="c" * 64),
            _row("fast", 2, "i2", 2.0, output="d" * 64),
            _row("base", 1, "i3", 1.0, output="e" * 64),
            _row("fast", 1, "i3", 2.0, output="e" * 64),
            _row("base", 2, "i3", 1.0, output="e" * 64),
            _row("fast", 2, "i3", 2.0, output="e" * 64),
        ]
        got = self.mod.summarize(rows)
        self.assertEqual(got["labels"], ["base", "fast"])
        self.assertEqual((got["baseline"], got["candidate"]), ("base", "fast"))
        self.assertEqual(got["trial_count"], 2)
        self.assertEqual(got["ids"], ["i1", "i2", "i3"])
        self.assertEqual(got["matched_output_ids"], ["i1", "i3"])
        self.assertAlmostEqual(got["per_id"]["i1"]["median_s"]["base"], 1.0)
        self.assertAlmostEqual(got["per_id"]["i1"]["median_s"]["fast"], 0.5)
        self.assertAlmostEqual(got["per_id"]["i1"]["saved_ms"], 500.0)
        self.assertAlmostEqual(got["per_id"]["i1"]["saved_pct"], 50.0)
        self.assertTrue(got["per_id"]["i1"]["matched_output"])
        self.assertFalse(got["per_id"]["i2"]["matched_output"])
        self.assertAlmostEqual(got["per_id"]["i3"]["saved_ms"], -1000.0)
        paired = got["paired"]["all"]
        self.assertEqual((paired["n"], paired["wins"], paired["ties"], paired["losses"]), (3, 1, 1, 1))
        self.assertAlmostEqual(paired["median_saved_ms"], 0.0)
        self.assertAlmostEqual(paired["median_saved_pct"], 0.0)
        matched = got["paired"]["matched_output"]
        self.assertEqual((matched["n"], matched["wins"], matched["losses"]), (2, 1, 1))
        self.assertAlmostEqual(matched["median_saved_ms"], -250.0)
        self.assertAlmostEqual(matched["median_saved_pct"], -25.0)
        self.assertEqual(got["durations"]["base"]["n"], 6)
        self.assertAlmostEqual(got["durations"]["base"]["median_s"], 1.05)
        self.assertAlmostEqual(got["durations"]["base"]["p95_s"], 2.0)
        self.assertAlmostEqual(got["durations"]["fast"]["p95_s"], 2.0)
        fast = got["correctness"]["all"]["fast"]
        self.assertEqual((fast["success"], fast["failures"], fast["total"], fast["call_mismatch"]), (5, 1, 6, 1))
        self.assertAlmostEqual(fast["success_rate"], 5 / 6)
        matched_fast = got["correctness"]["matched_output"]["fast"]
        self.assertEqual((matched_fast["success"], matched_fast["failures"], matched_fast["total"]), (4, 0, 4))

    def test_failures_are_counted_not_excluded(self) -> None:
        rows = [_row("base", t, elapsed=1.0) for t in (1, 2, 3)] + [
            _row("fast", 1, elapsed=0.5, finish="length"),
            _row("fast", 2, elapsed=0.5, calls=[copy.deepcopy(EXPECTED)] * 2),
            _row("fast", 3, elapsed=0.5, calls=[{"name": "get_weather", "arguments": {"city": "Tokyo"}}]),
        ]
        got = self.mod.summarize(rows)
        base = got["correctness"]["all"]["base"]
        fast = got["correctness"]["all"]["fast"]
        self.assertEqual((base["success"], base["failures"]), (3, 0))
        self.assertEqual(
            (fast["success"], fast["failures"], fast["incomplete_finish"], fast["call_mismatch"]), (0, 3, 1, 2)
        )
        self.assertEqual(fast["success_rate"], 0.0)

    def test_first_seen_label_order_is_retained(self) -> None:
        rows = [_row("zeta", 1), _row("alpha", 1)]
        got = self.mod.summarize(rows)
        self.assertEqual(got["labels"], ["zeta", "alpha"])
        self.assertEqual((got["baseline"], got["candidate"]), ("zeta", "alpha"))

    def test_rejects_invalid_datasets(self) -> None:
        def mutated(fn):
            rows = _grid()
            fn(rows)
            return rows

        def set_row(rows, label, pid, trial, **kw):
            for row in rows:
                if (row["label"], row["id"], row["trial"]) == (label, pid, trial):
                    row.update(kw)

        cases = {
            "empty": [],
            "one_label": [r for r in _grid() if r["label"] == "base"],
            "three_labels": _grid() + [_row("third", 1)],
            "duplicate": mutated(lambda r: r.append(dict(r[0]))),
            "missing_id": [r for r in _grid() if not (r["label"] == "fast" and r["id"] == "i2")],
            "missing_trial": [r for r in _grid() if not (r["label"] == "fast" and r["id"] == "i1" and r["trial"] == 2)],
            "trials_not_from_1": mutated(lambda r: [row.update(trial=row["trial"] + 1) for row in r]),
            "mixed_prompt": mutated(lambda r: set_row(r, "fast", "i1", 1, prompt_sha256="b" * 64)),
            "mixed_prefix": mutated(lambda r: set_row(r, "fast", "i1", 1, cached_tokens=9)),
            "mixed_expected": mutated(
                lambda r: set_row(r, "fast", "i1", 1, expected={"name": "get_weather", "arguments": {"city": "Tokyo"}})
            ),
            "extra_field": mutated(lambda r: r[0].update(extra=1)),
            "missing_field": mutated(lambda r: r[0].pop("calls")),
            "bad_hash": mutated(lambda r: r[0].update(output_sha256="xyz")),
            "bad_call_shape": mutated(lambda r: r[0].update(expected={"name": "get_weather"})),
        }
        for name, rows in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                self.mod.summarize(rows)
        for bad in (0, -1.0, math.inf, math.nan, True, "1.0"):
            rows = _grid()
            rows[0]["elapsed_s"] = bad
            with self.subTest(elapsed_s=repr(bad)), self.assertRaises(ValueError):
                self.mod.summarize(rows)


if __name__ == "__main__":
    unittest.main()

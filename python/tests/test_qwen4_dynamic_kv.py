# SPDX-License-Identifier: Apache-2.0
"""Admission errors must not discard a live conversation before any write."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from tests.test_qwen4_pkg import MockQwen4CDll
from yasakani.qwen4_native import (
    KvReservationError,
    Qwen4Engine,
    Qwen4Error,
    Qwen4NativeLib,
)


class KvAdmissionTests(unittest.TestCase):
    def test_over_limit_replacement_preserves_current_prefix(self) -> None:
        lib = Qwen4NativeLib(cdll=MockQwen4CDll())
        with Qwen4Engine("model.yq4", "table.ple8", max_ctx=32, lib=lib) as engine:
            _ = engine.prefill([8, 9])
            with self.assertRaises(Qwen4Error):
                _ = engine.read_prompt([10] * 33)
            self.assertEqual((engine.position(), engine.fed_ids), (2, (8, 9)))

    def test_failed_page_reservation_not_a_partial_prefill(self) -> None:
        dll = MockQwen4CDll()
        with Qwen4Engine(
            "model.yq4", "table.ple8", lib=Qwen4NativeLib(cdll=dll)
        ) as engine:
            _ = engine.prefill([8, 9])
            dll.fail_prefill_code = -11  # Pre-write reservation failure in the C ABI.
            with self.assertRaises(KvReservationError):
                _ = engine.prefill([10])
            self.assertEqual((engine.position(), engine.fed_ids), (2, (8, 9)))
            dll.fail_prefill_code = None
            _ = engine.prefill([10])
            self.assertEqual((engine.position(), engine.fed_ids), (3, (8, 9, 10)))

    def test_old_library_refuses_explicit_dynamic_request(self) -> None:
        lib = Qwen4NativeLib(cdll=MockQwen4CDll())
        with (
            patch.dict(os.environ, YSKN_Q4_DYNAMIC_KV="1"),
            self.assertRaisesRegex(Qwen4Error, "YSKN_Q4_DYNAMIC_KV"),
        ):
            _ = Qwen4Engine("model.yq4", "table.ple8", lib=lib)

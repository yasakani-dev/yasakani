# SPDX-License-Identifier: Apache-2.0
"""Two-GPU layer split of Qwen4 (--split-layer / --front-device): argument rules and CUDA ordinals, no GPU needed."""
import types
import unittest

from yasakani import cli, qwen4_cli
from yasakani._native import YasakaniError


def _det():
    gpu = lambda i: types.SimpleNamespace(index=i, uuid="GPU-%d" % i, total_mib=8192, free_mib=8000)
    return types.SimpleNamespace(gpus=[gpu(0), gpu(1)])


def _args(**kw):
    base = dict(device=1, split_layer=16, front_device=0, host_expert_layers="off")
    base.update(kw)
    return types.SimpleNamespace(**base)


class SplitOptions(unittest.TestCase):
    def test_parser(self):
        a = cli.build_parser().parse_args(["serve", "m", "--device", "1", "--split-layer", "16", "--front-device", "0"])
        self.assertEqual((a.split_layer, a.front_device, a.device), (16, 0, 1))

    def test_off_by_default(self):
        self.assertIsNone(qwen4_cli.split_front_gpu(_det(), _args(split_layer=None, front_device=None)))

    def test_rules(self):
        for bad in (dict(front_device=None), dict(front_device=1), dict(front_device=5), dict(split_layer=None),
                    dict(host_expert_layers="auto")):
            with self.subTest(bad), self.assertRaises(YasakaniError):
                qwen4_cli.split_front_gpu(_det(), _args(**bad))

    def test_ordinals_are_pinned_by_uuid(self):
        env = {}
        self.assertEqual(qwen4_cli.split_cuda_ordinals(_det(), _args(), env), (1, 0))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-0,GPU-1")

    def test_user_visible_devices_are_kept(self):
        env = {"CUDA_VISIBLE_DEVICES": "1,0"}
        self.assertEqual(qwen4_cli.split_cuda_ordinals(_det(), _args(), env), (1, 0))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1,0")


if __name__ == "__main__":
    unittest.main()

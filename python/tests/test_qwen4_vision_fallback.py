"""Qwen4 Vision CUDA primary / Vulkan iGPU fallback routing (on top of upstream vk-mtmd, no GPU needed)."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from yasakani import qwen4_runner as R


class _Eng:
    def __init__(self, fail=False):
        self.vision_loaded = False
        self.fail = fail
        self.loads = 0
        self.unloads = 0

    def load_vision(self, path):
        if self.fail:
            raise RuntimeError("cudaMalloc OOM")
        self.loads += 1
        self.vision_loaded = True

    def unload_vision(self):
        self.unloads += 1
        self.vision_loaded = False

    def encode_rgb_u8(self, a):
        return np.full((4, R.VISION_OUT_DIM), 1, np.float32)


class _VK:
    made = []

    def __init__(self, path, options, *, max_image_tokens=0):
        self.path = path
        self.options = options
        self.is_loaded = True
        _VK.made.append(self)

    def encode_rgb_u8(self, a):
        return np.full((4, R.VISION_OUT_DIM), 2, np.float32)

    def unload(self):
        self.is_loaded = False


_OPTS = SimpleNamespace(llama_dir="L", device="auto", threads=4)


def _img(d):
    return R.Qwen4PreparedImage(rgb_u8=np.zeros((1, 64, 64, 3), np.uint8), grid_thw=(1, 4, 4), n_tokens=4, digest=d)


class VisionFallbackRoutingTests(unittest.TestCase):
    def setUp(self):
        _VK.made = []
        self.free = {"v": 2000}
        p1 = mock.patch.object(R, "_query_gpu0_free_mib", lambda: self.free["v"])
        p2 = mock.patch("yasakani.qwen4_vision_vk.VulkanMtmdVisionEncoder", _VK)
        p3 = mock.patch.object(R, "_vision_log", lambda msg: None)
        for p in (p1, p2, p3):
            p.start()
            self.addCleanup(p.stop)

    def _cfg(self, **kw):
        return R.Qwen4VisionConfig("x.yskn", vision_fallback_path="m.gguf", vision_fallback_vk=_OPTS,
                                   vision_cuda_min_free_mib=1280, cache_bytes=0, **kw)

    def test_routing_by_free_vram(self):
        c, e = self._cfg(), _Eng()
        self.assertEqual(c.backend, "cuda")
        self.assertEqual(c.encode_with_cache(e, _img("a"))[0, 0], 1)          # >= 1280 -> CUDA
        self.free["v"] = 700
        self.assertEqual(c.encode_with_cache(e, _img("b"))[0, 0], 1)          # loaded, >= 512 -> stays CUDA
        self.free["v"] = 400
        self.assertEqual(c.encode_with_cache(e, _img("c"))[0, 0], 2)          # loaded, < 512 -> unload + Vulkan
        self.assertFalse(e.vision_loaded)
        self.assertEqual(e.unloads, 1)
        self.free["v"] = 1000
        self.assertEqual(c.encode_with_cache(e, _img("d"))[0, 0], 2)          # not loaded, < 1280 -> Vulkan
        self.assertEqual(e.loads, 1)
        self.free["v"] = None
        self.assertEqual(c.encode_with_cache(e, _img("e"))[0, 0], 1)          # unknown -> CUDA
        self.assertEqual(len(_VK.made), 1)                                   # one fallback encoder, reused
        self.assertIs(_VK.made[0].options, _OPTS)                            # upstream VkMtmdOptions passed through
        self.assertTrue(_VK.made[0].path.endswith("m.gguf"))

    def test_cuda_failure_falls_back(self):
        c, e = self._cfg(), _Eng(fail=True)
        self.assertEqual(c.encode_with_cache(e, _img("f"))[0, 0], 2)

    def test_close_unloads_fallback_encoder(self):
        c = self._cfg()
        self.free["v"] = 100
        c.encode_with_cache(_Eng(), _img("g"))
        enc = c._vk_fallback_encoder
        c.close()
        self.assertFalse(enc.is_loaded)

    def test_without_fallback_upstream_paths_unchanged(self):
        c, e = R.Qwen4VisionConfig("x.yskn", cache_bytes=0), _Eng()
        self.free["v"] = 10
        self.assertEqual(c.encode_with_cache(e, _img("h"))[0, 0], 1)          # plain CUDA ignores free VRAM
        self.assertIsNone(c.vision_fallback_path)
        # primary vk-mtmd backend: a fallback is ignored and never created
        c2 = R.Qwen4VisionConfig("m.gguf", vk_options=_OPTS, vision_fallback_path="z.gguf", vision_fallback_vk=_OPTS,
                                 cache_bytes=0)
        self.assertEqual(c2.backend, "vk-mtmd")
        self.assertIsNone(c2.vision_fallback_path)
        self.assertEqual(c2.encode_with_cache(_Eng(), _img("i"))[0, 0], 2)
        self.assertIsNone(c2._vk_fallback_encoder)

    def test_runner_unload_vision_frees_fallback(self):
        c = self._cfg()
        self.free["v"] = 100
        c.encode_with_cache(_Eng(), _img("j"))
        runner = R.Qwen4Runner.__new__(R.Qwen4Runner)
        runner._vision = c
        runner.engine = _Eng()
        runner.engine.vision_loaded = True
        R.Qwen4Runner.unload_vision(runner)
        self.assertFalse(runner.engine.vision_loaded)
        self.assertFalse(c._vk_fallback_encoder.is_loaded)

    def test_cli_options_are_qwen4_gated(self):
        from yasakani import cli_common
        for k in ("vision_fallback_file", "vision_cuda_min_free_mib"):
            self.assertIn(k, cli_common.SUPPORTED_OPTIONS)
            self.assertEqual(cli_common.SUPPORTED_OPTIONS[k].families, frozenset({"qwen4"}))

    def test_argparse_has_flags(self):
        from yasakani import cli
        p = cli.build_parser()
        ns = p.parse_args(["serve", "--model-dir", "x", "--vision-fallback-file", "m.gguf",
                           "--vision-cuda-min-free-mib", "1280"])
        self.assertEqual(ns.vision_fallback_file, "m.gguf")
        self.assertEqual(ns.vision_cuda_min_free_mib, 1280)


class FallbackOptionResolutionTests(unittest.TestCase):
    """qwen4_cli.vision_fallback_options / vision_cuda_min_free_mib (no GPU, placeholder llama.cpp folder)."""

    def setUp(self):
        from yasakani import qwen4_cli as Q
        from yasakani import qwen4_vision_vk as vk
        self.Q, self.vk = Q, vk
        env = {k: v for k, v in os.environ.items() if not k.startswith(("YASAKANI_", "YSKN_", "MTMD_"))}
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.llama = self.d / "llama"
        self.llama.mkdir()
        from yasakani._mtmd import lib_name
        for s in ("ggml-base", "ggml", "llama", "mtmd", "ggml-vulkan", "ggml-cpu-haswell"):
            (self.llama / lib_name(s)).write_bytes(b"")
        self.mm = self.d / "mmproj.gguf"
        self.mm.write_bytes(b"GGUF")
        p2 = mock.patch.object(vk, "check_mmproj", lambda path: Path(os.path.abspath(path)))
        p2.start()
        self.addCleanup(p2.stop)

    def _args(self, **kw):
        base = dict(vision_fallback_file=None, vision_vk_llama_dir=None, vision_vk_device=None, vision_cuda_min_free_mib=None)
        base.update(kw)
        return SimpleNamespace(**base)

    def test_none_without_flag(self):
        self.assertEqual(self.Q.vision_fallback_options(self._args()), (None, None, None))

    def test_flag_with_llama_dir(self):
        path, opts, note = self.Q.vision_fallback_options(
            self._args(vision_fallback_file=str(self.mm), vision_vk_llama_dir=str(self.llama)))
        self.assertEqual(path, Path(os.path.abspath(self.mm)))
        self.assertEqual(opts.llama_dir, os.path.abspath(self.llama))
        self.assertEqual(opts.device, "auto")
        self.assertIsNone(note)

    def test_env_file_and_env_llama_dir(self):
        os.environ["YASAKANI_Q4_VISION_FALLBACK_FILE"] = str(self.mm)
        os.environ["YASAKANI_VISION_VK_LLAMA_DIR"] = str(self.llama)
        path, opts, _ = self.Q.vision_fallback_options(self._args())
        self.assertIsNotNone(path)
        self.assertEqual(opts.llama_dir, os.path.abspath(self.llama))

    def test_missing_llama_dir_is_an_error(self):
        from yasakani._native import YasakaniError
        with self.assertRaises(YasakaniError):   # no --vision-vk-llama-dir / variable: the folder has no default
            self.Q.vision_fallback_options(self._args(vision_fallback_file=str(self.mm)))
        with self.assertRaises(YasakaniError):
            self.Q.vision_fallback_options(
                self._args(vision_fallback_file=str(self.mm), vision_vk_llama_dir=str(self.d / "nope")))

    def test_vision_off_conflicts(self):
        from yasakani._native import YasakaniError
        with self.assertRaises(YasakaniError):
            self.Q.vision_fallback_options(self._args(vision_fallback_file=str(self.mm)), "off")

    def test_ignored_when_primary_is_vk(self):
        path, opts, note = self.Q.vision_fallback_options(self._args(vision_fallback_file=str(self.mm)), None, _OPTS)
        self.assertIsNone(path)
        self.assertIn("ignored", note)

    def test_min_free(self):
        self.assertEqual(self.Q.vision_cuda_min_free_mib(self._args()), 1280)
        self.assertEqual(self.Q.vision_cuda_min_free_mib(self._args(vision_cuda_min_free_mib=-5)), 0)
        os.environ["YASAKANI_VISION_CUDA_MIN_FREE_MIB"] = "900"
        self.assertEqual(self.Q.vision_cuda_min_free_mib(self._args()), 900)


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Optional Looped Qwen3.8-27B adapter resolution, SHA-256 verification and environment wiring.

The adapter checkpoint (``v3.1/ckpt_200.safetensors``, 251 MB, MIT license, by
``jasontitus/loopedqwen`` / ``sliderforthewin/Looped-Qwen3.8-27B``) is not
redistributed with YASAKANI and the core package never performs network
downloads.  Place the downloaded checkpoint in the model folder
(``<model-dir>/loop_adapter/ckpt_200.safetensors``), in the local cache
(``~/.cache/yasakani/loop_adapters/v3.1/ckpt_200.safetensors``), or pass
``--loop-adapter PATH`` (or ``$YASAKANI_LOOP_ADAPTER``).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional

from ._native import YasakaniError

DEFAULT_LOOP_REPO = "sliderforthewin/Looped-Qwen3.8-27B"
DEFAULT_LOOP_VERSION = "v3.1"
DEFAULT_LOOP_FILENAME = "ckpt_200.safetensors"
DEFAULT_LOOP_META_FILENAME = "ckpt_200.json"
DEFAULT_LOOP_SHA256 = "f2f8e31f596384ce7ce04aba43aac76d0215a3db48dd9e9393b0cf42fd1ec1f6"
DEFAULT_LOOP_URL = (
    "https://huggingface.co/%s/resolve/main/%s/%s"
    % (DEFAULT_LOOP_REPO, DEFAULT_LOOP_VERSION, DEFAULT_LOOP_FILENAME)
)
DEFAULT_LOOP_META_URL = (
    "https://huggingface.co/%s/resolve/main/%s/%s"
    % (DEFAULT_LOOP_REPO, DEFAULT_LOOP_VERSION, DEFAULT_LOOP_META_FILENAME)
)

LOOP_PASSES_MIN = 1
LOOP_PASSES_MAX = 8
LOOP_OMEGA_MIN = -1.0
LOOP_OMEGA_MAX = 1.0


def default_loop_omega(passes: int) -> float:
    """Recommended default LoopCD-Hidden weight for ``passes``."""
    return 0.15 if int(passes) >= 3 else 0.0


def parse_loop_passes(raw, *, env: bool = True) -> int:
    """Parse ``--loop`` / ``$YASAKANI_LOOP`` into an integer in ``1..8`` (1 = off)."""
    val = raw
    if val is None and env:
        s = (os.environ.get("YASAKANI_LOOP") or "").strip()
        if s:
            val = s
    if val is None:
        return 1
    try:
        n = int(val)
    except (TypeError, ValueError) as ex:
        raise YasakaniError("--loop must be an integer between %d and %d (got %r)" % (LOOP_PASSES_MIN, LOOP_PASSES_MAX, val)) from ex
    if n < LOOP_PASSES_MIN or n > LOOP_PASSES_MAX:
        raise YasakaniError("--loop must be between %d and %d (got %d)" % (LOOP_PASSES_MIN, LOOP_PASSES_MAX, n))
    return n


def parse_loop_omega(raw, passes: int, *, env: bool = True) -> float:
    """Parse ``--loop-omega`` / ``$YASAKANI_LOOP_OMEGA`` into a validated float."""
    val = raw
    if val is None and env:
        s = (os.environ.get("YASAKANI_LOOP_OMEGA") or "").strip()
        if s:
            val = s
    if val is None:
        return default_loop_omega(passes)
    try:
        om = float(val)
    except (TypeError, ValueError) as ex:
        raise YasakaniError("--loop-omega must be a number in [%g, %g] (got %r)" % (LOOP_OMEGA_MIN, LOOP_OMEGA_MAX, val)) from ex
    if not math.isfinite(om) or om < LOOP_OMEGA_MIN or om > LOOP_OMEGA_MAX:
        raise YasakaniError("--loop-omega must be finite and in [%g, %g] (got %r)" % (LOOP_OMEGA_MIN, LOOP_OMEGA_MAX, val))
    return om


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def default_cache_dir() -> Path:
    base = (os.environ.get("YASAKANI_CACHE_DIR") or "").strip()
    if base:
        return Path(base).expanduser() / "loop_adapters" / DEFAULT_LOOP_VERSION
    return Path.home() / ".cache" / "yasakani" / "loop_adapters" / DEFAULT_LOOP_VERSION


def resolve_loop_adapter(
    adapter_arg: Optional[str],
    model_dir: Optional[Path] = None,
    *,
    verify_default_sha256: bool = True,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Locate a local Looped Qwen3.8-27B adapter checkpoint (offline only; never downloads)."""
    explicit = adapter_arg or (os.environ.get("YASAKANI_LOOP_ADAPTER") or "").strip() or None
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise YasakaniError("loop adapter file not found: %s" % p)
        if p.suffix.lower() != ".safetensors":
            raise YasakaniError("loop adapter must be a .safetensors file: %s" % p)
        return p.resolve()

    candidates = []
    if model_dir is not None:
        md = Path(model_dir)
        candidates.append(md / "loop_adapter" / DEFAULT_LOOP_FILENAME)
        candidates.append(md / DEFAULT_LOOP_FILENAME)
    cdir = cache_dir if cache_dir is not None else default_cache_dir()
    cached = cdir / DEFAULT_LOOP_FILENAME
    candidates.append(cached)

    for cand in candidates:
        if cand.is_file():
            if verify_default_sha256 and cand == cached:
                got = sha256_file(cand)
                if got.lower() != DEFAULT_LOOP_SHA256:
                    raise YasakaniError(
                        "cached loop adapter %s failed SHA-256 check (got %s, expected %s); "
                        "re-download %s and %s"
                        % (cand, got, DEFAULT_LOOP_SHA256, DEFAULT_LOOP_URL, DEFAULT_LOOP_META_URL)
                    )
            return cand.resolve()

    raise YasakaniError(
        "Looped Qwen3.8-27B adapter not found locally.  Download %s (and sibling %s, MIT license, ~251 MB, "
        "SHA-256 %s) into %s or pass --loop-adapter PATH."
        % (DEFAULT_LOOP_URL, DEFAULT_LOOP_META_FILENAME, DEFAULT_LOOP_SHA256[:16], cdir)
    )


def loop_env_overrides(
    passes: int,
    omega: Optional[float],
    adapter_path: Optional[Path],
    *,
    think_only: bool = True,
) -> Dict[str, str]:
    """Build ``YSKN_LOOP_*`` overrides for :meth:`RuntimeProfile.default`."""
    n = parse_loop_passes(passes, env=False)
    if n <= 1:
        return {}
    if adapter_path is None:
        raise YasakaniError("--loop %d requires an adapter checkpoint path" % n)
    om = parse_loop_omega(omega, n, env=False)
    return {
        "YSKN_LOOP_ADAPTER": str(Path(adapter_path).resolve()),
        "YSKN_LOOP_PASSES": str(n),
        "YSKN_LOOP_OMEGA": "%.4f" % om,
        "YSKN_LOOP_THINK_ONLY": "1" if think_only else "0",
    }


# ---- Looped Qwen4-35B-A3B adapter resolution & LoopCD helpers ------------------------------------------------------
QWEN4_DEFAULT_LOOP_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"
QWEN4_DEFAULT_LOOP_FILENAME = "loop_adapter_mlx.safetensors"
QWEN4_DEFAULT_LOOP_META_FILENAME = "loop_adapter_mlx.json"
QWEN4_LOOP_REFS = ("first", "prev")


def _first_env(names) -> Optional[str]:
    for key in names:
        v = (os.environ.get(key) or "").strip()
        if v:
            return v
    return None


def _parse_bool_env(val: str, name: str) -> bool:
    low = val.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise YasakaniError("%s must be 0 or 1 (got %r)" % (name, val))


def parse_qwen4_loop_passes(raw, *, env: bool = True, default: int = 1) -> int:
    """Parse ``--loop`` / Qwen4 loop passes env into ``1..8`` (1 = off)."""
    val = raw
    if val is None and env:
        val = _first_env(("YASAKANI_Q4_LOOP_PASSES", "YSKN_Q4_LOOP_PASSES", "YASAKANI_LOOP", "YSKN_LOOP_PASSES"))
    if val is None:
        return int(default)
    try:
        n = int(val)
    except (TypeError, ValueError) as ex:
        raise YasakaniError("--loop must be an integer between %d and %d (got %r)" % (LOOP_PASSES_MIN, LOOP_PASSES_MAX, val)) from ex
    if n < LOOP_PASSES_MIN or n > LOOP_PASSES_MAX:
        raise YasakaniError("--loop must be between %d and %d (got %d)" % (LOOP_PASSES_MIN, LOOP_PASSES_MAX, n))
    return n


def parse_qwen4_loop_omega(raw, *, env: bool = True, default: float = 0.0) -> float:
    """Parse ``--loop-omega`` / Qwen4 omega env into a validated float in ``[-1, 1]``."""
    val = raw
    if val is None and env:
        val = _first_env(("YASAKANI_Q4_LOOP_OMEGA", "YSKN_Q4_LOOP_OMEGA", "YASAKANI_LOOP_OMEGA"))
    if val is None:
        return float(default)
    try:
        om = float(val)
    except (TypeError, ValueError) as ex:
        raise YasakaniError("--loop-omega must be a number in [%g, %g] (got %r)" % (LOOP_OMEGA_MIN, LOOP_OMEGA_MAX, val)) from ex
    if not math.isfinite(om) or om < LOOP_OMEGA_MIN or om > LOOP_OMEGA_MAX:
        raise YasakaniError("--loop-omega must be finite and in [%g, %g] (got %r)" % (LOOP_OMEGA_MIN, LOOP_OMEGA_MAX, val))
    return om


def parse_qwen4_loop_ref(raw, *, env: bool = True, default: str = "first") -> str:
    """Parse ``--loop-ref`` / Qwen4 ref env into ``'first'`` or ``'prev'``."""
    val = raw
    if val is None and env:
        val = _first_env(("YASAKANI_Q4_LOOP_REF", "YSKN_Q4_LOOP_REF"))
    if val is None:
        val = default
    s = str(val or "").strip().lower()
    if s not in QWEN4_LOOP_REFS:
        raise YasakaniError("--loop-ref must be 'first' or 'prev' (got %r)" % (val,))
    return s


def parse_qwen4_loop_think_only(
    think_only_arg: bool = False,
    all_tokens_arg: bool = False,
    *,
    env: bool = True,
    default: bool = False,
) -> bool:
    """Resolve Qwen4 LoopCD token mask (default: all tokens ``False``, unlike Qwen3.8)."""
    if think_only_arg and all_tokens_arg:
        raise YasakaniError("cannot combine --loop-think-only with --loop-all-tokens")
    if think_only_arg:
        return True
    if all_tokens_arg:
        return False
    if env:
        for key in ("YASAKANI_Q4_LOOP_THINK_ONLY", "YSKN_Q4_LOOP_THINK_ONLY"):
            v = (os.environ.get(key) or "").strip()
            if v:
                return _parse_bool_env(v, key)
    return bool(default)


def read_qwen4_loop_metadata(adapter_path: Path) -> Dict[str, Any]:
    """Read sibling ``.json`` manifest next to a Qwen4 loop adapter (returns ``{}`` if absent)."""
    p = Path(adapter_path)
    meta_candidates = []
    if p.is_dir():
        meta_candidates.append(p / QWEN4_DEFAULT_LOOP_META_FILENAME)
    else:
        meta_candidates.append(p.with_suffix(".json"))
        meta_candidates.append(p.parent / QWEN4_DEFAULT_LOOP_META_FILENAME)
    for mp in meta_candidates:
        if mp.is_file():
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
            except Exception as ex:
                raise YasakaniError("invalid Qwen4 loop adapter metadata %s: %s" % (mp, ex)) from ex
            if not isinstance(data, dict):
                raise YasakaniError("Qwen4 loop adapter metadata %s must be a JSON object" % mp)
            return data
    return {}


def _qwen4_cache_roots() -> list:
    base = (os.environ.get("YASAKANI_CACHE_DIR") or "").strip()
    root = Path(base).expanduser() / "loop_adapters" if base else Path.home() / ".cache" / "yasakani" / "loop_adapters"
    return [root / "qwen4", root / "Looped-Qwen4-35B-A3B"]


def _resolve_qwen4_explicit(path_str: str, passes: Optional[int]) -> Path:
    p = Path(path_str).expanduser()
    if p.is_dir():
        direct = p / QWEN4_DEFAULT_LOOP_FILENAME
        if direct.is_file():
            return direct.resolve()
        if passes is not None and passes > 1:
            sub = p / "mlx" / ("default_t%d" % passes) / QWEN4_DEFAULT_LOOP_FILENAME
            if sub.is_file():
                return sub.resolve()
        st_files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".safetensors")
        if len(st_files) == 1:
            return st_files[0].resolve()
        raise YasakaniError("Qwen4 loop adapter directory does not contain %s: %s" % (QWEN4_DEFAULT_LOOP_FILENAME, p))
    if not p.is_file():
        raise YasakaniError("Qwen4 loop adapter file not found: %s" % p)
    if p.suffix.lower() != ".safetensors":
        raise YasakaniError("Qwen4 loop adapter must be a .safetensors file or directory: %s" % p)
    return p.resolve()


def resolve_qwen4_loop_adapter(
    adapter_arg: Optional[str],
    model_dir: Optional[Path] = None,
    *,
    passes: Optional[int] = None,
    env: bool = True,
) -> Path:
    """Locate a local Looped-Qwen4-35B-A3B adapter checkpoint (offline only; never downloads)."""
    explicit = adapter_arg or (_first_env(("YASAKANI_Q4_LOOP_ADAPTER", "YSKN_Q4_LOOP_ADAPTER", "YASAKANI_LOOP_ADAPTER")) if env else None)
    if explicit:
        return _resolve_qwen4_explicit(explicit, passes)

    candidates = []
    if model_dir is not None:
        md = Path(model_dir)
        if passes is not None and passes > 1:
            candidates.extend([
                md / ("loop_adapter_t%d" % passes) / QWEN4_DEFAULT_LOOP_FILENAME,
                md / "loop_adapter" / ("default_t%d" % passes) / QWEN4_DEFAULT_LOOP_FILENAME,
                md / "Looped-Qwen4-35B-A3B" / "mlx" / ("default_t%d" % passes) / QWEN4_DEFAULT_LOOP_FILENAME,
            ])
        candidates.extend([
            md / "loop_adapter" / QWEN4_DEFAULT_LOOP_FILENAME,
            md / QWEN4_DEFAULT_LOOP_FILENAME,
        ])
    for cr in _qwen4_cache_roots():
        if passes is not None and passes > 1:
            candidates.extend([
                cr / ("default_t%d" % passes) / QWEN4_DEFAULT_LOOP_FILENAME,
                cr / "mlx" / ("default_t%d" % passes) / QWEN4_DEFAULT_LOOP_FILENAME,
            ])
        candidates.append(cr / QWEN4_DEFAULT_LOOP_FILENAME)

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    raise YasakaniError(
        "Looped-Qwen4-35B-A3B adapter not found locally.  Download %s from https://huggingface.co/%s "
        "(e.g. mlx/default_t%d/) and pass --loop-adapter PATH (or set $YASAKANI_Q4_LOOP_ADAPTER)."
        % (QWEN4_DEFAULT_LOOP_FILENAME, QWEN4_DEFAULT_LOOP_REPO, passes if (passes and passes > 1) else 3)
    )


def qwen4_loop_env_overrides(
    passes: int,
    omega: Optional[float],
    adapter_path: Optional[Path],
    *,
    ref: str = "first",
    think_only: bool = False,
    zero: bool = False,
) -> Dict[str, str]:
    """Build ``YSKN_Q4_LOOP_*`` environment variables for Qwen4 C ABI creation."""
    n = parse_qwen4_loop_passes(passes, env=False)
    if n <= 1:
        return {"YSKN_Q4_LOOP_PASSES": "1"}
    if not zero and adapter_path is None:
        raise YasakaniError("--loop %d requires a Qwen4 adapter checkpoint path" % n)
    om = parse_qwen4_loop_omega(omega, env=False, default=0.0)
    rf = parse_qwen4_loop_ref(ref, env=False, default="first")
    out = {
        "YSKN_Q4_LOOP_PASSES": str(n),
        "YSKN_Q4_LOOP_OMEGA": "%.4f" % om,
        "YSKN_Q4_LOOP_REF": rf,
        "YSKN_Q4_LOOP_THINK_ONLY": "1" if think_only else "0",
        "YSKN_Q4_LOOP_ZERO": "1" if zero else "0",
    }
    if adapter_path is not None and not zero:
        out["YSKN_Q4_LOOP_ADAPTER"] = str(Path(adapter_path).resolve())
    return out

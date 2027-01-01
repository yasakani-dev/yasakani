# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Fail-closed Mindfall MongrelKV request validation, security policy, and cache-salt isolation.

Consumes the canonical ``mongrelkv`` Python package directly (ZERO duplicated wire codec logic,
ZERO hardcoded local paths). Disabled by default with zero hot-path overhead when a request
carries neither ``mongrel_kv`` nor ``cache_salt``.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass, field
import errno
import hashlib
import hmac
import inspect
import json
import os
from pathlib import Path
import re
import stat
import struct
import threading
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
import zlib

import numpy as np

from .core.types import RequestError

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX8_RE = re.compile(r"^(?:0x)?[0-9a-f]{1,8}$")
_MAX_SALT_BYTES = 256
_MAX_INLINE_BYTES_DEFAULT = 32 * 1024 * 1024
_MAX_PAGE_BYTES_DEFAULT = 1024 * 1024 * 1024
_MAX_JSON_SIDE_BYTES = 4 * 1024 * 1024
_DEFAULT_DIGEST_CACHE_ENTRIES = 512
_DEFAULT_DIGEST_CACHE_BYTES = 64 * 1024 * 1024
_DEFAULT_IMMUTABLE_CACHE_ENTRIES = 256
_DEFAULT_IMMUTABLE_CACHE_BYTES = 64 * 1024 * 1024
_VERIFY_SUPPORTS_PRECOMPUTED: Optional[bool] = None


class _BoundedLruCache:
    """Thread-safe LRU cache bounded strictly by both entry count and memory bytes."""

    def __init__(self, max_entries: int, max_bytes: int) -> None:
        self._max_entries = max(0, int(max_entries))
        self._max_bytes = max(0, int(max_bytes))
        self._items: "OrderedDict[Any, Tuple[Any, int]]" = OrderedDict()
        self._total_bytes = 0

    def get(self, key: Any) -> Any:
        item = self._items.get(key)
        if item is None:
            return None
        self._items.move_to_end(key)
        return item[0]

    def put(self, key: Any, value: Any, nbytes: int) -> None:
        nbytes = max(1, int(nbytes))
        if self._max_entries <= 0 or self._max_bytes <= 0 or nbytes > self._max_bytes:
            return
        old = self._items.pop(key, None)
        if old is not None:
            self._total_bytes -= old[1]
        while self._items and (
            len(self._items) >= self._max_entries or self._total_bytes + nbytes > self._max_bytes
        ):
            _, (_, evicted_bytes) = self._items.popitem(last=False)
            self._total_bytes -= evicted_bytes
        self._items[key] = (value, nbytes)
        self._total_bytes += nbytes

    def clear(self) -> None:
        self._items.clear()
        self._total_bytes = 0

    @property
    def entries(self) -> int:
        return len(self._items)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes


@dataclass(frozen=True)
class _VerifiedPageSummary:
    """Compact verified metadata cached after full wire + security validation (zero large tensors)."""

    fmt: str
    page_sha256: str
    page_crc32: int
    n_tokens: int
    is_sparse_global_only: bool
    has_manifest: bool
    manifest_system_prompt_sha256: Optional[str]
    manifest_vo_basis_sha256: Optional[str]
    manifest_is_oscar_rv_folded: Optional[bool]
    manifest_has_base_fingerprint: bool
    manifest_has_hmac_binding: bool
    captured_token_origin: int
    valid_from_ts: Optional[int]
    valid_to_ts: Optional[int]
    mhsp_model_fingerprint_hex: str

    @property
    def memory_bytes(self) -> int:
        return 512


class _MongrelKvRuntimeState:
    """Per-MongrelKvConfig thread-safe runtime caches (HMAC key, base fingerprint, digest & immutable caches)."""

    def __init__(
        self,
        digest_max_entries: int,
        digest_max_bytes: int,
        immutable_max_entries: int,
        immutable_max_bytes: int,
    ) -> None:
        self.lock = threading.Lock()
        self.generation = 0
        self.hmac_loaded = False
        self.hmac_key: Optional[bytes] = None
        self.base_fp_loaded = False
        self.base_fp_obj: Optional[dict[str, Any]] = None
        self.digest_cache = _BoundedLruCache(digest_max_entries, digest_max_bytes)
        self.immutable_cache = _BoundedLruCache(immutable_max_entries, immutable_max_bytes)
        self.digest_hits = 0
        self.digest_misses = 0
        self.immutable_hits = 0
        self.immutable_misses = 0
        self.hmac_loads = 0
        self.base_fp_loads = 0

    def invalidate(self) -> None:
        with self.lock:
            self.generation += 1
            self.hmac_loaded = False
            self.hmac_key = None
            self.base_fp_loaded = False
            self.base_fp_obj = None
            self.digest_cache.clear()
            self.immutable_cache.clear()

    def stats(self) -> Dict[str, int]:
        with self.lock:
            return {
                "generation": self.generation,
                "digest_hits": self.digest_hits,
                "digest_misses": self.digest_misses,
                "immutable_hits": self.immutable_hits,
                "immutable_misses": self.immutable_misses,
                "hmac_loads": self.hmac_loads,
                "base_fp_loads": self.base_fp_loads,
                "digest_entries": self.digest_cache.entries,
                "digest_bytes": self.digest_cache.total_bytes,
                "immutable_entries": self.immutable_cache.entries,
                "immutable_bytes": self.immutable_cache.total_bytes,
            }


@dataclass(frozen=True)
class MongrelKvConfig:
    """Server-wide fail-closed MongrelKV policy (disabled by default)."""

    allowed_dirs: Tuple[str, ...] = ()
    hmac_key_file: str = ""
    base_fingerprint_path: str = ""
    allow_inline: bool = False
    max_page_bytes: int = _MAX_PAGE_BYTES_DEFAULT
    max_inline_bytes: int = _MAX_INLINE_BYTES_DEFAULT
    runtime_oscar_rv_folded: Optional[bool] = None
    immutable_page_cache: bool = False
    digest_cache_max_entries: int = _DEFAULT_DIGEST_CACHE_ENTRIES
    digest_cache_max_bytes: int = _DEFAULT_DIGEST_CACHE_BYTES
    immutable_page_cache_max_entries: int = _DEFAULT_IMMUTABLE_CACHE_ENTRIES
    immutable_page_cache_max_bytes: int = _DEFAULT_IMMUTABLE_CACHE_BYTES
    _state: _MongrelKvRuntimeState = field(
        default=None,  # type: ignore[assignment]
        init=False,
        repr=False,
        compare=False,
        hash=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_state",
            _MongrelKvRuntimeState(
                self.digest_cache_max_entries,
                self.digest_cache_max_bytes,
                self.immutable_page_cache_max_entries,
                self.immutable_page_cache_max_bytes,
            ),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.allowed_dirs) or self.allow_inline

    def invalidate_caches(self) -> None:
        """Clear cached HMAC key, base fingerprint, digest cache, and immutable page cache."""
        self._state.invalidate()

    def cache_stats(self) -> Dict[str, int]:
        """Return a snapshot of host validation and caching telemetry counters."""
        return self._state.stats()

    @classmethod
    def from_args(cls, args: Any) -> "MongrelKvConfig":
        raw_dirs = getattr(args, "enable_mongrel_kv_dir", None) or ()
        dirs = tuple(str(d) for d in raw_dirs if d)
        hmac_file = str(getattr(args, "mongrel_kv_hmac_key_file", "") or "")
        base_fp = str(getattr(args, "mongrel_kv_base_fingerprint", "") or "")
        allow_inline = bool(getattr(args, "mongrel_kv_allow_inline", False))
        immutable_cache = bool(getattr(args, "mongrel_kv_immutable_page_cache", False))
        return cls(
            allowed_dirs=dirs,
            hmac_key_file=hmac_file,
            base_fingerprint_path=base_fp,
            allow_inline=allow_inline,
            immutable_page_cache=immutable_cache,
        )


@dataclass(frozen=True)
class MongrelKvPlan:
    """Validated, staged MongrelKV page plan passed from HTTP validation to the engine adapter."""

    fmt: str                     # "MKKV" or "MHSP"
    raw_bytes: bytes             # Exact verified wire bytes (prevents disk TOCTOU between Python and native C ABI)
    page_sha256: str
    page_crc32: int
    n_tokens: int
    pos_offset: int
    captured_token_origin: int
    is_sparse_global_only: bool
    cache_salt: str
    tenant_id: str = ""
    system_prompt_sha256: str = ""
    base_fingerprint_sha256: str = ""


def escape_standard_cache_salt(salt: str) -> str:
    """Prevent caller-supplied standard salts from forging the ``mongrelkv:`` namespace (spec/SECURITY.md §5)."""
    if salt.startswith("mongrelkv:"):
        return "standard:" + salt
    return salt


def compute_cache_salt(
    page_sha256s: Sequence[str],
    *,
    tenant_id: str = "",
    pos_offset: int = 0,
    system_prompt_sha256: str = "",
    base_fingerprint: str = "",
) -> str:
    """Compute normative spec/SECURITY.md §5 prefix-cache isolation salt (``mongrelkv:<64-hex>``)."""
    if isinstance(pos_offset, bool) or not isinstance(pos_offset, int) or pos_offset < 0 or pos_offset > 0xFFFFFFFF:
        raise RequestError("mongrel_kv: pos_offset must be an integer in [0, 2^32 - 1]")
    if "\x00" in tenant_id:
        raise RequestError("mongrel_kv: tenant_id must not contain NUL bytes")
    sys_norm = system_prompt_sha256.strip().lower()
    bfp_norm = base_fingerprint.strip().lower()
    if "\x00" in sys_norm or "\x00" in bfp_norm:
        raise RequestError("mongrel_kv: cache salt digest fields must not contain NUL bytes")
    h = hashlib.sha256()
    h.update(b"mongrelkv:salt_v1:")
    h.update(tenant_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(struct.pack("<I", int(pos_offset)))
    h.update(b"\x00")
    h.update(sys_norm.encode("utf-8"))
    h.update(b"\x00")
    h.update(bfp_norm.encode("utf-8"))
    for digest in page_sha256s:
        d_norm = digest.strip().lower()
        if "\x00" in d_norm:
            raise RequestError("mongrel_kv: page_sha256 must not contain NUL bytes")
        h.update(b"\x00")
        h.update(d_norm.encode("utf-8"))
    return "mongrelkv:" + h.hexdigest()


def _import_mongrelkv():
    try:
        import mongrelkv  # type: ignore[import-not-found]
        from mongrelkv import mkkv as mk_mkkv  # type: ignore[import-not-found]
        from mongrelkv import security as mk_sec  # type: ignore[import-not-found]
        from mongrelkv.chsp import CascadeStatePage  # type: ignore[import-not-found]
        from mongrelkv.mhsp import Qwen4StatePage  # type: ignore[import-not-found]
        from mongrelkv.mkkv import MongrelKVPage  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RequestError(
            "mongrel_kv: canonical `mongrelkv` Python package is not installed or on PYTHONPATH"
        ) from exc
    return mongrelkv, mk_sec, mk_mkkv, MongrelKVPage, Qwen4StatePage, CascadeStatePage


_EMPTY_F32 = np.empty((0,), dtype=np.float32)


def _validate_mkkv_no_dequant(raw_blob: bytes, mk_mkkv: Any, mk_sec: Any) -> Any:
    """Strictly validate an MKKV v1/v2 wire blob WITHOUT allocating/dequantizing full FP32 arrays.

    Performs every header, scope, descriptor, length, 256 MiB ceiling, trailing-byte, and
    vectorized finiteness/canonicality check directly over zero-copy memoryview slices,
    returning a lightweight ``MongrelKVPage`` whose metadata matches ``parse_mkkv`` identically.
    """
    resolve_blob = getattr(mk_sec, "resolve_max_blob_bytes", None)
    max_blob = int(resolve_blob()) if callable(resolve_blob) else int(mk_sec.MAX_MONGREL_KV_BLOB_BYTES)
    resolve_decoded = getattr(mk_sec, "resolve_max_decoded_bytes", None)
    max_decoded = int(resolve_decoded()) if callable(resolve_decoded) else int(mk_sec.MAX_DECODED_BYTES)
    if len(raw_blob) > max_blob:
        hard_max = int(getattr(mk_sec, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        hint = (
            f"exceeds hard maximum {hard_max} bytes"
            if len(raw_blob) > hard_max
            else f"set MONGRELKV_MAX_BLOB_BYTES to at least {len(raw_blob)} to override"
        )
        raise mk_sec.MongrelKVValidationError(
            f"MKKV blob length {len(raw_blob)} exceeds {max_blob} bytes ({hint})"
        )
    if len(raw_blob) < mk_mkkv.MKKV_HEADER_BYTES:
        raise mk_sec.MongrelKVValidationError(
            f"MKKV blob truncated: {len(raw_blob)} < {mk_mkkv.MKKV_HEADER_BYTES}-byte header"
        )
    (
        magic,
        version,
        scope_id,
        quant_byte,
        group_size,
        n_kv_heads,
        n_tokens,
        n_layers,
        flags,
    ) = struct.unpack_from(mk_mkkv.MKKV_HEADER_FMT, raw_blob, 0)
    if magic != mk_mkkv.MKKV_MAGIC:
        raise mk_sec.MongrelKVValidationError(
            f"MKKV magic mismatch: got {magic!r}, expected {mk_mkkv.MKKV_MAGIC!r}"
        )
    if flags != 0:
        raise mk_sec.MongrelKVValidationError(f"Unsupported non-zero MKKV flags 0x{flags:04x}")
    is_generic_global = scope_id == 8
    if is_generic_global:
        scope = "generic_global"
        if n_layers < 1 or n_layers > 64:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV generic_global n_layers ({n_layers}) must be in 1..=64"
            )
        exp_layers = None
    else:
        if scope_id not in mk_mkkv.WIRE_ID_TO_SCOPE:
            raise mk_sec.MongrelKVValidationError(f"Unknown MKKV scope_id {scope_id}")
        scope = mk_mkkv.WIRE_ID_TO_SCOPE[scope_id]
        exp_layers = mk_mkkv.SCOPE_LAYERS[scope]
        if n_layers != len(exp_layers):
            raise mk_sec.MongrelKVValidationError(
                f"MKKV n_layers ({n_layers}) != expected {len(exp_layers)} for scope {scope!r}"
            )
    if n_tokens == 0 or n_kv_heads == 0:
        raise mk_sec.MongrelKVValidationError(
            f"MKKV invalid geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads}"
        )

    KvQuantKind = mk_mkkv.KvQuantKind
    if version == mk_mkkv.MKKV_VERSION_V1:
        is_mixed_v2 = False
        page_quant = KvQuantKind.from_v1_u8(quant_byte)
        if group_size != page_quant.group_size:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV v1 group_size ({group_size}) != expected {page_quant.group_size}"
            )
        desc_size = mk_mkkv.MKKV_V1_LAYER_DESC_BYTES
    elif version == mk_mkkv.MKKV_VERSION_V2:
        is_mixed_v2 = True
        page_quant = KvQuantKind.BF16
        if quant_byte != mk_mkkv.MKKV_QUANT_MIXED_V2:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0xFF"
            )
        if group_size != 0:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV v2 header group_size ({group_size}) must be 0"
            )
        desc_size = mk_mkkv.MKKV_V2_LAYER_DESC_BYTES
    else:
        raise mk_sec.MongrelKVValidationError(
            f"Unsupported MKKV version {version} (expected 1 or 2)"
        )

    mv = memoryview(raw_blob)
    pos = mk_mkkv.MKKV_HEADER_BYTES
    total_decoded_bytes = 0
    layers = []

    def _validate_tensor_slice(d_view: memoryview, s_view: memoryview, lq: Any) -> None:
        if lq == KvQuantKind.BF16:
            u16 = np.frombuffer(d_view, dtype="<u2")
            if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
                raise mk_sec.MongrelKVValidationError("BF16 payload contains non-finite value")
            return
        scales_u16 = np.frombuffer(s_view, dtype="<u2")
        if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise mk_sec.MongrelKVValidationError("MKKV scales contain non-finite FP16 value")
        if lq == KvQuantKind.INT8_G32:
            if np.any((scales_u16 & np.uint16(0x8000)) != 0):
                raise mk_sec.MongrelKVValidationError("MKKV int8_g32 contains negative FP16 scale")
            q_i8 = np.frombuffer(d_view, dtype=np.int8).reshape(-1, 32)
            if np.any(q_i8 == np.int8(-128)):
                raise mk_sec.MongrelKVValidationError(
                    "MKKV int8_g32 contains non-canonical quantized value -128"
                )
            zero_scales = scales_u16 == 0
            if np.any(zero_scales) and np.any(q_i8[zero_scales] != 0):
                raise mk_sec.MongrelKVValidationError(
                    "MKKV int8_g32 has zero scale with non-zero quantized element"
                )
            return
        if lq != KvQuantKind.INT4_G32:
            raise mk_sec.MongrelKVValidationError(f"Unsupported MKKV quant kind {lq!r}")

    prev_lid = -1
    for idx in range(n_layers):
        if pos + desc_size > len(raw_blob):
            raise mk_sec.MongrelKVValidationError(f"MKKV truncated layer descriptor at index {idx}")
        if not is_mixed_v2:
            lid, hd, is_glob_b, res, k_len, v_len, ks_len, vs_len = struct.unpack_from(
                mk_mkkv.MKKV_V1_LAYER_DESC_FMT, raw_blob, pos
            )
            if is_glob_b > 1:
                raise mk_sec.MongrelKVValidationError(f"MKKV v1 invalid is_global byte {is_glob_b}")
            if res != 0:
                raise mk_sec.MongrelKVValidationError(f"MKKV v1 layer {lid} non-zero reserved byte 0x{res:02x}")
            if is_generic_global:
                if is_glob_b != 1:
                    raise mk_sec.MongrelKVValidationError(
                        f"MKKV v1 generic_global layer {lid} requires is_global=1, got {is_glob_b}"
                    )
                exp_glob = True
            else:
                exp_lid = exp_layers[idx]
                exp_glob = mk_mkkv.is_global_layer(exp_lid)
                if (is_glob_b == 1) != exp_glob:
                    raise mk_sec.MongrelKVValidationError(
                        f"MKKV v1 layer {lid} is_global={is_glob_b == 1} != expected {exp_glob}"
                    )
            lq = page_quant
        else:
            lid, hd, lq_byte, lgs, res0, res1, k_len, v_len, ks_len, vs_len = struct.unpack_from(
                mk_mkkv.MKKV_V2_LAYER_DESC_FMT, raw_blob, pos
            )
            lq = KvQuantKind.from_v2_u8(lq_byte)
            if lgs != lq.group_size:
                raise mk_sec.MongrelKVValidationError(
                    f"MKKV v2 layer {lid} layer_group_size ({lgs}) != expected {lq.group_size}"
                )
            if res0 != 0 or res1 != 0:
                raise mk_sec.MongrelKVValidationError(
                    f"MKKV v2 layer {lid} non-zero reserved bytes ({res0}, {res1})"
                )
            exp_glob = True if is_generic_global else mk_mkkv.is_global_layer(exp_layers[idx])
        pos += desc_size

        if is_generic_global:
            if lid <= prev_lid:
                raise mk_sec.MongrelKVValidationError(
                    f"MKKV generic_global layer[{idx}] id ({lid}) must be strictly ascending after {prev_lid}"
                )
            prev_lid = lid
        else:
            exp_lid = exp_layers[idx]
            if lid != exp_lid:
                raise mk_sec.MongrelKVValidationError(
                    f"MKKV layer[{idx}] id ({lid}) != expected {exp_lid} for scope {scope!r}"
                )
        exp_data_len, exp_scales_len = mk_mkkv._expected_mkkv_layer_lengths(lq, n_tokens, n_kv_heads, hd)
        if k_len != exp_data_len or v_len != exp_data_len:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV layer {lid} k/v byte lengths ({k_len}/{v_len}) != expected {exp_data_len}"
            )
        if ks_len != exp_scales_len or vs_len != exp_scales_len:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV layer {lid} scale byte lengths ({ks_len}/{vs_len}) != expected {exp_scales_len}"
            )
        need = k_len + v_len + ks_len + vs_len
        if pos + need > len(raw_blob):
            raise mk_sec.MongrelKVValidationError(
                f"MKKV layer {lid} truncated payload: need {need} bytes at offset {pos}"
            )
        total_decoded_bytes += n_tokens * n_kv_heads * hd * 2 * 4
        k_start = pos
        v_start = k_start + k_len
        ks_start = v_start + v_len
        vs_start = ks_start + ks_len
        pos = vs_start + vs_len
        layers.append((lid, hd, exp_glob, lq, k_start, v_start, ks_start, vs_start, pos))

    if pos != len(raw_blob):
        raise mk_sec.MongrelKVValidationError(
            f"MKKV trailing bytes after payload: {len(raw_blob) - pos} unexpected byte(s)"
        )
    if total_decoded_bytes > max_decoded:
        hard_max = int(getattr(mk_sec, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        hint = (
            f"exceeds hard maximum {hard_max} bytes"
            if total_decoded_bytes > hard_max
            else f"set MONGRELKV_MAX_DECODED_BYTES to at least {total_decoded_bytes} to override"
        )
        raise mk_sec.MongrelKVValidationError(
            f"MKKV decoded FP32 size {total_decoded_bytes} exceeds {max_decoded} bytes ({hint})"
        )
    validated_layers = []
    for lid, hd, exp_glob, lq, k_start, v_start, ks_start, vs_start, end_pos in layers:
        _validate_tensor_slice(mv[k_start:v_start], mv[ks_start:vs_start], lq)
        _validate_tensor_slice(mv[v_start:ks_start], mv[vs_start:end_pos], lq)
        validated_layers.append(
            mk_mkkv.MongrelKVLayer(
                layer_id=lid,
                head_dim=hd,
                is_global=exp_glob,
                quant=lq,
                k=_EMPTY_F32,
                v=_EMPTY_F32,
            )
        )
    layers = validated_layers

    return mk_mkkv.MongrelKVPage(
        version=version,
        is_mixed_v2=is_mixed_v2,
        scope=scope,
        page_quant=page_quant,
        group_size=group_size,
        n_kv_heads=n_kv_heads,
        n_tokens=n_tokens,
        layers=tuple(layers),
    )


def _parse_page_fast(raw_blob: bytes, mk_mkkv: Any, mk_sec: Any) -> Any:
    if len(raw_blob) >= 4 and raw_blob[:4] == mk_mkkv.MKKV_MAGIC:
        return _validate_mkkv_no_dequant(raw_blob, mk_mkkv, mk_sec)
    meta_fn = getattr(mk_sec, "parse_mongrelkv_page_metadata", None)
    if callable(meta_fn):
        return meta_fn(raw_blob, validate_numeric=True)
    return mk_sec.parse_mongrelkv_page(raw_blob)


def _verify_supports_precomputed(mk_sec: Any) -> bool:
    global _VERIFY_SUPPORTS_PRECOMPUTED
    if _VERIFY_SUPPORTS_PRECOMPUTED is None:
        try:
            params = inspect.signature(mk_sec.verify_page_security).parameters
            _VERIFY_SUPPORTS_PRECOMPUTED = (
                "precomputed_sha256" in params and "precomputed_crc32" in params
            )
        except Exception:
            _VERIFY_SUPPORTS_PRECOMPUTED = False
    return _VERIFY_SUPPORTS_PRECOMPUTED


def _read_fd_exact_bounded(fd: int, max_bytes: int, label: str, mk_sec: Any) -> bytes:
    """Read an already-opened regular file fd without pre-allocating `max_bytes + 1` bytes."""
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise mk_sec.MongrelKVSecurityError(f"Path is not a regular file: {label}")
        if st.st_size > max_bytes:
            raise mk_sec.MongrelKVValidationError(
                f"File {label} size {st.st_size} exceeds {max_bytes}-byte ceiling"
            )
        with os.fdopen(fd, "rb") as f:
            fd = -1
            if st.st_size > 0:
                data = f.read(st.st_size)
                if len(data) < st.st_size:
                    return data
                extra = f.read(1)
                if not extra:
                    return data
                chunks = [data, extra]
                total = len(data) + len(extra)
            else:
                extra = f.read(1)
                if not extra:
                    return b""
                chunks = [extra]
                total = len(extra)
            while total <= max_bytes:
                chunk = f.read(min((max_bytes - total) + 1, 4 * 1024 * 1024))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            if total > max_bytes:
                raise mk_sec.MongrelKVValidationError(
                    f"File {label} exceeded {max_bytes}-byte ceiling during read"
                )
            return b"".join(chunks)
    finally:
        if fd >= 0:
            os.close(fd)


def _read_confined_leaf_exact(
    parent_fd: int,
    leaf_name: str,
    max_bytes: int,
    label: str,
    mk_sec: Any,
    *,
    optional: bool = False,
) -> Optional[bytes]:
    _, _, leaf_flags = mk_sec._require_posix_confinement_flags()
    try:
        fd = os.open(leaf_name, leaf_flags, dir_fd=parent_fd)
    except FileNotFoundError:
        if optional:
            return None
        raise mk_sec.MongrelKVSecurityError(f"MongrelKV file not found: {label}") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise mk_sec.MongrelKVSecurityError(
                f"Refusing to open symlinked file: {label}"
            ) from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR, errno.EACCES):
            raise mk_sec.MongrelKVSecurityError(
                f"Path is not a readable regular file: {label}"
            ) from exc
        raise mk_sec.MongrelKVValidationError(f"Cannot open {label}: {exc}") from exc
    return _read_fd_exact_bounded(fd, max_bytes, label, mk_sec)


def _read_confined_bundle_raw_once(
    allowed_dirs: Sequence[str],
    rel_path: str,
    manifest_rel: Optional[str],
    max_page_bytes: int,
    mk_sec: Any,
) -> Tuple[bytes, Optional[bytes], Optional[str], Optional[bytes]]:
    """Read page + optional sibling .manifest.json (raw bytes) + .raw in a SINGLE descriptor-pinned pass."""
    last_not_found: Optional[Exception] = None
    for d in allowed_dirs:
        parent_fd = -1
        raw_manifest: Optional[bytes] = None
        manifest_label: Optional[str] = None
        try:
            parent_fd, leaf, _ = mk_sec._open_confined_parent_dirfd(d, rel_path)
            raw_blob = _read_confined_leaf_exact(
                parent_fd, leaf, max_page_bytes, rel_path, mk_sec, optional=False
            )
            assert raw_blob is not None
            if len(raw_blob) == 0:
                raise mk_sec.MongrelKVValidationError(
                    f"MongrelKV page file size 0 outside [1, {max_page_bytes}]"
                )
            stem = Path(leaf).stem
            raw_sidecar_bytes = _read_confined_leaf_exact(
                parent_fd, f"{stem}.raw", max_page_bytes, f"{stem}.raw", mk_sec, optional=True
            )
            if manifest_rel is None:
                raw_manifest = _read_confined_leaf_exact(
                    parent_fd,
                    f"{stem}.manifest.json",
                    _MAX_JSON_SIDE_BYTES,
                    f"{stem}.manifest.json",
                    mk_sec,
                    optional=True,
                )
                if raw_manifest is not None:
                    manifest_label = f"{stem}.manifest.json"
                else:
                    raw_manifest = _read_confined_leaf_exact(
                        parent_fd,
                        f"{leaf}.manifest.json",
                        _MAX_JSON_SIDE_BYTES,
                        f"{leaf}.manifest.json",
                        mk_sec,
                        optional=True,
                    )
                    if raw_manifest is not None:
                        manifest_label = f"{leaf}.manifest.json"
        except mk_sec.MongrelKVSecurityError as exc:
            msg = str(exc)
            if "not found" in msg.lower():
                last_not_found = exc
                continue
            raise RequestError(f"mongrel_kv: {exc}") from None
        except mk_sec.MongrelKVError as exc:
            raise RequestError(f"mongrel_kv: {exc}") from None
        finally:
            if parent_fd >= 0:
                os.close(parent_fd)

        if manifest_rel is not None:
            m_parent_fd = -1
            try:
                m_parent_fd, m_leaf, _ = mk_sec._open_confined_parent_dirfd(d, manifest_rel)
                raw_manifest = _read_confined_leaf_exact(
                    m_parent_fd, m_leaf, _MAX_JSON_SIDE_BYTES, manifest_rel, mk_sec, optional=False
                )
                assert raw_manifest is not None
                manifest_label = manifest_rel
            except mk_sec.MongrelKVError as exc:
                raise RequestError(f"mongrel_kv: {exc}") from None
            finally:
                if m_parent_fd >= 0:
                    os.close(m_parent_fd)

        return raw_blob, raw_manifest, manifest_label, raw_sidecar_bytes

    raise RequestError(f"mongrel_kv: {last_not_found or 'page path not found in allowlisted directories'}")


def _read_confined_bundle_once(
    allowed_dirs: Sequence[str],
    rel_path: str,
    manifest_rel: Optional[str],
    max_page_bytes: int,
    mk_sec: Any,
) -> Tuple[bytes, Optional[dict[str, Any]], Optional[bytes]]:
    raw_blob, raw_manifest, manifest_label, raw_sidecar_bytes = _read_confined_bundle_raw_once(
        allowed_dirs, rel_path, manifest_rel, max_page_bytes, mk_sec
    )
    manifest_obj: Optional[dict[str, Any]] = None
    if raw_manifest is not None:
        try:
            manifest_obj = mk_sec.parse_strict_json_object(raw_manifest, manifest_label or "manifest.json")
        except mk_sec.MongrelKVError as exc:
            raise RequestError(f"mongrel_kv: {exc}") from None
    return raw_blob, manifest_obj, raw_sidecar_bytes


def _read_regular_file_strict(path_str: str, max_bytes: int, label: str, *, check_mode_0600: bool = False) -> bytes:
    if not path_str or "\x00" in path_str:
        raise RequestError(f"mongrel_kv: invalid {label} path")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(path_str, flags)
    except OSError as exc:
        raise RequestError(f"mongrel_kv: cannot open {label}: {exc}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RequestError(f"mongrel_kv: {label} is not a regular file")
        if check_mode_0600 and os.name == "posix" and (st.st_mode & 0o077) != 0:
            raise RequestError(f"mongrel_kv: {label} must not be group/world-accessible (chmod 0600)")
        if st.st_size > max_bytes:
            raise RequestError(f"mongrel_kv: {label} exceeds {max_bytes}-byte ceiling")
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise RequestError(f"mongrel_kv: {label} exceeded {max_bytes}-byte ceiling")
    return data


def _load_hmac_key(config: MongrelKvConfig) -> Optional[bytes]:
    if not config.hmac_key_file:
        return None
    st = config._state
    with st.lock:
        if st.hmac_loaded:
            return st.hmac_key
        gen = st.generation
    raw = _read_regular_file_strict(config.hmac_key_file, 65536, "hmac_key_file", check_mode_0600=True)
    key = raw.rstrip(b"\r\n")
    if not key:
        raise RequestError("mongrel_kv: HMAC key file must not be empty")
    with st.lock:
        if st.generation == gen and not st.hmac_loaded:
            st.hmac_key = key
            st.hmac_loaded = True
            st.hmac_loads += 1
        elif st.hmac_loaded:
            return st.hmac_key
    return key


def _get_server_base_fingerprint(config: MongrelKvConfig, mk_sec: Any) -> Optional[dict[str, Any]]:
    if not config.base_fingerprint_path:
        return None
    st = config._state
    with st.lock:
        if st.base_fp_loaded:
            return st.base_fp_obj
        gen = st.generation
    obj = _load_base_fingerprint(config.base_fingerprint_path, mk_sec)
    with st.lock:
        if st.generation == gen and not st.base_fp_loaded:
            st.base_fp_obj = obj
            st.base_fp_loaded = True
            st.base_fp_loads += 1
        elif st.base_fp_loaded:
            return st.base_fp_obj
    return obj


def _compute_policy_digest(
    hmac_key: Optional[bytes],
    expected_base_fp_obj: Optional[Mapping[str, Any]],
    runtime_folded: Optional[bool],
) -> str:
    h = hashlib.sha256()
    h.update(b"mongrelkv:policy_v1:")
    if hmac_key is not None:
        h.update(b"H1:")
        h.update(hashlib.sha256(hmac_key).digest())
    else:
        h.update(b"H0:")
    if expected_base_fp_obj is not None:
        vo = str(expected_base_fp_obj.get("vo_basis_sha256", "")).strip().lower()
        fld = expected_base_fp_obj.get("is_oscar_rv_folded")
        h.update(f"B1:{vo}:{fld!r}:".encode("utf-8"))
    else:
        h.update(b"B0:")
    h.update(f"R:{runtime_folded!r}".encode("utf-8"))
    return h.hexdigest()


def _parse_manifest_ts(manifest_obj: Mapping[str, Any], key: str) -> Optional[int]:
    if key not in manifest_obj or manifest_obj[key] is None:
        return None
    val = manifest_obj[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise RequestError(f"mongrel_kv: manifest {key} must be a non-negative integer")
    return int(val)


def _enforce_temporal_window(summary: _VerifiedPageSummary) -> None:
    if not summary.has_manifest:
        return
    now_ts = int(time.time())
    if summary.valid_from_ts is not None and now_ts < summary.valid_from_ts:
        raise RequestError(
            f"mongrel_kv: manifest valid_from_ts {summary.valid_from_ts} is in the future (now={now_ts})"
        )
    if summary.valid_to_ts is not None and summary.valid_to_ts > 0 and now_ts > summary.valid_to_ts:
        raise RequestError(
            f"mongrel_kv: manifest expired at valid_to_ts {summary.valid_to_ts} (now={now_ts})"
        )


def _build_verified_summary(
    page_obj: Any,
    blob_sha256: str,
    blob_crc32: int,
    manifest_obj: Optional[Mapping[str, Any]],
    *,
    MongrelKVPage: Any,
    Qwen4StatePage: Any,
    CascadeStatePage: Any,
) -> _VerifiedPageSummary:
    if isinstance(page_obj, CascadeStatePage):
        raise RequestError("mongrel_kv: CHSP hybrid pages are not supported by YASAKANI (unsupported architecture)")
    if isinstance(page_obj, MongrelKVPage):
        fmt = "MKKV"
        n_tokens = int(page_obj.n_tokens)
        is_sparse = not any(not layer.is_global for layer in page_obj.layers) and len(page_obj.layers) > 0
        mhsp_model_fp = ""
    elif isinstance(page_obj, Qwen4StatePage):
        if getattr(page_obj.header, "enable_thinking", 0):
            raise RequestError("mongrel_kv: MHSP header enable_thinking must be 0")
        fmt = "MHSP"
        n_tokens = int(page_obj.envelope.n_pos)
        is_sparse = False
        mhsp_model_fp = page_obj.envelope.model_fingerprint.hex()
    else:
        raise RequestError("mongrel_kv: unsupported page format")

    has_manifest = isinstance(manifest_obj, Mapping)
    mf_sys: Optional[str] = None
    mf_vo: Optional[str] = None
    mf_folded: Optional[bool] = None
    mf_has_bf = False
    mf_has_hmac_binding = False
    captured_origin = 0
    valid_from_ts: Optional[int] = None
    valid_to_ts: Optional[int] = None
    if has_manifest:
        assert manifest_obj is not None
        if isinstance(manifest_obj.get("vo_basis_sha256"), str) and manifest_obj["vo_basis_sha256"].strip():
            nested_bf = manifest_obj.get("base_fingerprint")
            nested_vo = nested_bf.get("vo_basis_sha256") if isinstance(nested_bf, Mapping) else None
            if not isinstance(nested_vo, str) or not hmac.compare_digest(
                nested_vo.strip().lower(), manifest_obj["vo_basis_sha256"].strip().lower()
            ):
                raise RequestError("mongrel_kv: unsigned or mismatched top-level vo_basis_sha256 in manifest")
        raw_sys = manifest_obj.get("system_prompt_sha256")
        if isinstance(raw_sys, str) and raw_sys.strip():
            mf_sys = raw_sys.strip().lower()
        nested = manifest_obj.get("base_fingerprint")
        if isinstance(nested, Mapping):
            mf_has_bf = True
            nvo = nested.get("vo_basis_sha256")
            if isinstance(nvo, str) and nvo.strip():
                mf_vo = nvo.strip().lower()
            nfld = nested.get("is_oscar_rv_folded")
            if isinstance(nfld, bool):
                mf_folded = nfld
        mf_has_hmac_binding = bool(
            isinstance(manifest_obj.get("content_hash"), str)
            and manifest_obj["content_hash"].strip()
            and isinstance(manifest_obj.get("checksum"), str)
            and manifest_obj["checksum"].strip()
        )
        if manifest_obj.get("captured_token_origin") is not None:
            co = manifest_obj["captured_token_origin"]
            if isinstance(co, bool) or not isinstance(co, int) or co < 0 or co > 0xFFFFFFFF:
                raise RequestError("mongrel_kv: manifest captured_token_origin must be an integer in [0, 2^32 - 1]")
            captured_origin = int(co)
        valid_from_ts = _parse_manifest_ts(manifest_obj, "valid_from_ts")
        valid_to_ts = _parse_manifest_ts(manifest_obj, "valid_to_ts")

    return _VerifiedPageSummary(
        fmt=fmt,
        page_sha256=blob_sha256,
        page_crc32=blob_crc32,
        n_tokens=n_tokens,
        is_sparse_global_only=is_sparse,
        has_manifest=has_manifest,
        manifest_system_prompt_sha256=mf_sys,
        manifest_vo_basis_sha256=mf_vo,
        manifest_is_oscar_rv_folded=mf_folded,
        manifest_has_base_fingerprint=mf_has_bf,
        manifest_has_hmac_binding=mf_has_hmac_binding,
        captured_token_origin=captured_origin,
        valid_from_ts=valid_from_ts,
        valid_to_ts=valid_to_ts,
        mhsp_model_fingerprint_hex=mhsp_model_fp,
    )


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant {token!r} forbidden")


def _loads_json_no_dups(text: str) -> Any:
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key {k!r}")
            out[k] = v
        return out
    return json.loads(text, object_pairs_hook=_hook, parse_constant=_reject_json_constant)


def _load_base_fingerprint(path_str: str, mk_sec: Any) -> dict[str, Any]:
    raw = _read_regular_file_strict(path_str, _MAX_JSON_SIDE_BYTES, "base_fingerprint")
    try:
        obj = _loads_json_no_dups(raw.decode("utf-8"))
    except Exception as exc:
        raise RequestError(f"mongrel_kv: malformed base_fingerprint JSON: {exc}") from None
    try:
        return mk_sec._validate_base_fingerprint_obj(obj, "base_fingerprint")
    except mk_sec.MongrelKVError as exc:
        raise RequestError(f"mongrel_kv: {exc}") from None


def _check_safe_string(val: Any, name: str, *, max_len: int = _MAX_SALT_BYTES) -> str:
    if not isinstance(val, str):
        raise RequestError(f"{name}: expected a string")
    if any(ord(ch) < 0x20 for ch in val):
        raise RequestError(f"{name}: must not contain ASCII control characters")
    if len(val.encode("utf-8")) > max_len:
        raise RequestError(f"{name}: exceeds {max_len} bytes")
    return val


def _resolve_in_allowlist(rel_path: str, allowed_dirs: Sequence[str], mk_sec: Any) -> Tuple[str, Path]:
    last_not_found: Optional[Exception] = None
    for d in allowed_dirs:
        try:
            resolved = mk_sec.resolve_mongrelkv_page_path(rel_path, d)
            return d, resolved
        except mk_sec.MongrelKVSecurityError as exc:
            msg = str(exc)
            if "not found" in msg.lower():
                last_not_found = exc
                continue
            raise RequestError(f"mongrel_kv: {exc}") from None
        except mk_sec.MongrelKVError as exc:
            raise RequestError(f"mongrel_kv: {exc}") from None
    raise RequestError(f"mongrel_kv: {last_not_found or 'page path not found in allowlisted directories'}")


_NON_THINKING_EFFORTS = frozenset({"none", "off", "disabled", "false", "no_think"})
_MULTIMODAL_PART_TYPES = frozenset({"image_url", "input_image", "image", "video_url", "input_video", "video", "input_audio"})
_MULTIMODAL_MEDIA_KEYS = frozenset(
    {"image_url", "input_image", "image", "video_url", "input_video", "video", "audio", "input_audio", "source"}
)
_BUDGET_KEYS = (
    "thinking_budget",
    "thinking_budget_tokens",
    "thinking_token_budget",
    "max_thinking_tokens",
    "reasoning_budget",
    "reasoning_budget_tokens",
    "reasoning_max_tokens",
)


def _is_effort_disabled(val: Any) -> bool:
    if val is None or val == "" or val is False:
        return True
    return isinstance(val, str) and val.strip().lower() in _NON_THINKING_EFFORTS


def _check_zero_budget(val: Any, name: str) -> None:
    if val is None:
        return
    if isinstance(val, bool) or not isinstance(val, int) or val != 0:
        raise RequestError(f"mongrel_kv: {name} must be 0/disabled")


def _check_disabled_thinking_value(val: Any, name: str) -> None:
    if val is None or val is False:
        return
    if isinstance(val, Mapping):
        if val.get("type") != "disabled":
            raise RequestError(f"mongrel_kv: {name} must be disabled")
        for k, v in val.items():
            if k == "type":
                continue
            if k == "budget_tokens":
                _check_zero_budget(v, f"{name}.budget_tokens")
            elif v is not None and v is not False:
                raise RequestError(f"mongrel_kv: {name}.{k} must be disabled when mongrel_kv is active")
        return
    raise RequestError(f"mongrel_kv: {name} must be disabled")


def _check_disabled_reasoning_value(reasoning: Any, name: str) -> None:
    if isinstance(reasoning, Mapping):
        if not reasoning:
            raise RequestError(f"mongrel_kv: empty {name} object activates default reasoning and is forbidden")
        for k, v in reasoning.items():
            if k == "effort":
                if not _is_effort_disabled(v):
                    raise RequestError(f"mongrel_kv: {name}.effort must be disabled when mongrel_kv is active")
            elif k == "summary":
                if v is not None and v != "" and (not isinstance(v, str) or v.strip().lower() != "none"):
                    raise RequestError(f"mongrel_kv: {name}.summary must be disabled when mongrel_kv is active")
            elif k in ("budget_tokens", "max_tokens", "thinking_budget"):
                _check_zero_budget(v, f"{name}.{k}")
            elif v is not None and v is not False:
                raise RequestError(f"mongrel_kv: {name}.{k} must be disabled when mongrel_kv is active")
    elif reasoning is not None and not _is_effort_disabled(reasoning):
        raise RequestError(f"mongrel_kv: {name} must be disabled when mongrel_kv is active")


def _check_disabled_output_config_value(oc: Any, name: str) -> None:
    if oc is None:
        return
    if not isinstance(oc, Mapping):
        raise RequestError(f"mongrel_kv: {name} must be an object")
    if "effort" in oc and not _is_effort_disabled(oc["effort"]):
        raise RequestError(f"mongrel_kv: {name}.effort must be none/disabled when mongrel_kv is active")


def validate_no_thinking_fields(body: Mapping[str, Any]) -> None:
    """Fail closed (RequestError / HTTP 400) if any thinking, reasoning, or effort field is active."""
    if "enable_thinking" in body and body["enable_thinking"] is not None and body["enable_thinking"] is not False:
        raise RequestError("mongrel_kv: enable_thinking must be false")
    if "clear_thinking" in body and body["clear_thinking"] is not None and body["clear_thinking"] is not True:
        raise RequestError("mongrel_kv: clear_thinking must be true or absent when mongrel_kv is active")
    if "preserve_thinking" in body and body["preserve_thinking"] is not None and body["preserve_thinking"] is not False:
        raise RequestError("mongrel_kv: preserve_thinking must be false")
    if "thinking_mode" in body and not _is_effort_disabled(body["thinking_mode"]):
        raise RequestError("mongrel_kv: thinking_mode must be disabled")
    if "reasoning_effort" in body and not _is_effort_disabled(body["reasoning_effort"]):
        raise RequestError("mongrel_kv: reasoning_effort must be none/disabled")
    for ekey in ("effort", "effort_name"):
        if ekey in body and not _is_effort_disabled(body[ekey]):
            raise RequestError(f"mongrel_kv: {ekey} must be none/disabled")
    for bkey in _BUDGET_KEYS:
        if bkey in body:
            _check_zero_budget(body[bkey], bkey)
    if "thinking" in body:
        _check_disabled_thinking_value(body["thinking"], "thinking")
    if "output_config" in body:
        _check_disabled_output_config_value(body["output_config"], "output_config")
    if "chat_template_kwargs" in body and body["chat_template_kwargs"] is not None:
        ctk = body["chat_template_kwargs"]
        if not isinstance(ctk, Mapping):
            raise RequestError("mongrel_kv: chat_template_kwargs must be an object")
        if "enable_thinking" in ctk and ctk["enable_thinking"] is not None and ctk["enable_thinking"] is not False:
            raise RequestError("mongrel_kv: chat_template_kwargs.enable_thinking must be false")
        if "clear_thinking" in ctk and ctk["clear_thinking"] is not None and ctk["clear_thinking"] is not True:
            raise RequestError("mongrel_kv: chat_template_kwargs.clear_thinking must be true or absent")
        if "thinking" in ctk:
            _check_disabled_thinking_value(ctk["thinking"], "chat_template_kwargs.thinking")
        if "reasoning" in ctk:
            _check_disabled_reasoning_value(ctk["reasoning"], "chat_template_kwargs.reasoning")
        if "output_config" in ctk:
            _check_disabled_output_config_value(ctk["output_config"], "chat_template_kwargs.output_config")
        if "preserve_thinking" in ctk and ctk["preserve_thinking"] is not None and ctk["preserve_thinking"] is not False:
            raise RequestError("mongrel_kv: chat_template_kwargs.preserve_thinking must be false")
        if "thinking_mode" in ctk and not _is_effort_disabled(ctk["thinking_mode"]):
            raise RequestError("mongrel_kv: chat_template_kwargs.thinking_mode must be disabled")
        if "reasoning_effort" in ctk and not _is_effort_disabled(ctk["reasoning_effort"]):
            raise RequestError("mongrel_kv: chat_template_kwargs.reasoning_effort must be none/disabled")
        for ekey in ("effort", "effort_name"):
            if ekey in ctk and not _is_effort_disabled(ctk[ekey]):
                raise RequestError(f"mongrel_kv: chat_template_kwargs.{ekey} must be none/disabled")
        for bkey in _BUDGET_KEYS:
            if bkey in ctk:
                _check_zero_budget(ctk[bkey], f"chat_template_kwargs.{bkey}")
    _check_disabled_reasoning_value(body.get("reasoning"), "reasoning")


_check_no_thinking = validate_no_thinking_fields


def _mapping_has_media(m: Mapping[str, Any]) -> bool:
    t = m.get("type")
    if t in _MULTIMODAL_PART_TYPES:
        return True
    for k in _MULTIMODAL_MEDIA_KEYS:
        if k in m and m[k] is not None:
            return True
    return False


def _check_no_media(items: Optional[Sequence[Any]]) -> None:
    if not items or not isinstance(items, (list, tuple)):
        return
    for m in items:
        if not isinstance(m, Mapping):
            continue
        if _mapping_has_media(m):
            raise RequestError("mongrel_kv: multimodal/non-text content cannot be combined with mongrel_kv")
        for field in ("content", "output"):
            c = m.get(field)
            if isinstance(c, Mapping) and _mapping_has_media(c):
                raise RequestError("mongrel_kv: multimodal/non-text content cannot be combined with mongrel_kv")
            if isinstance(c, list):
                for p in c:
                    if isinstance(p, Mapping) and (
                        p.get("type") not in (None, "text", "input_text", "output_text") or _mapping_has_media(p)
                    ):
                        raise RequestError("mongrel_kv: multimodal/non-text content cannot be combined with mongrel_kv")


def validate_mongrel_kv_request(
    body: Mapping[str, Any],
    config: Optional[MongrelKvConfig],
    *,
    messages: Optional[Sequence[Any]] = None,
    arch: Optional[str] = None,
) -> Tuple[Optional[MongrelKvPlan], str]:
    """Validate optional ``mongrel_kv`` and ``cache_salt`` request fields before streaming.

    Returns ``(MongrelKvPlan_or_None, effective_cache_salt)``. Raises :class:`RequestError`
    (HTTP 400) on any policy, security, integrity, wire, or unsupported-architecture error.
    Zero overhead when neither field is present.
    """
    raw_mk = body.get("mongrel_kv")
    raw_salt = body.get("cache_salt")
    if raw_mk is None and raw_salt is None:
        return None, ""

    if raw_mk is None:
        salt = _check_safe_string(raw_salt, "cache_salt")
        return None, escape_standard_cache_salt(salt)

    if not isinstance(raw_mk, Mapping):
        raise RequestError("mongrel_kv: expected a JSON object")
    if config is None or not config.enabled:
        raise RequestError(
            "mongrel_kv: disabled on this server (configure --enable-mongrel-kv-dir or --mongrel-kv-allow-inline)"
        )

    _check_no_thinking(body)
    _check_no_media(messages)
    _check_no_media(body.get("messages"))
    _check_no_media(body.get("input"))

    page_path = raw_mk.get("page_path")
    page_b64 = raw_mk.get("page_b64")
    if (page_path is None) == (page_b64 is None):
        raise RequestError("mongrel_kv: specify exactly one of page_path or page_b64")

    pos_raw = raw_mk.get("pos_offset", 0)
    if isinstance(pos_raw, bool) or not isinstance(pos_raw, int) or pos_raw < 0 or pos_raw > 0xFFFFFFFF:
        raise RequestError("mongrel_kv.pos_offset: expected an integer in [0, 2^32 - 1]")
    pos_offset = int(pos_raw)

    tenant_id = ""
    if raw_mk.get("tenant_id") is not None:
        tenant_id = _check_safe_string(raw_mk["tenant_id"], "mongrel_kv.tenant_id")

    expected_sha256: Optional[str] = None
    if raw_mk.get("sha256") is not None:
        s = _check_safe_string(raw_mk["sha256"], "mongrel_kv.sha256", max_len=64).lower()
        if not _HEX64_RE.match(s):
            raise RequestError("mongrel_kv.sha256: expected 64 lowercase hex characters")
        expected_sha256 = s

    expected_crc32: Optional[str] = None
    if raw_mk.get("crc32") is not None:
        c = raw_mk["crc32"]
        if isinstance(c, bool):
            raise RequestError("mongrel_kv.crc32: expected uint32 or 8-hex string")
        if isinstance(c, int):
            if c < 0 or c > 0xFFFFFFFF:
                raise RequestError("mongrel_kv.crc32: out of uint32 range")
            expected_crc32 = f"{c:08x}"
        elif isinstance(c, str) and _HEX8_RE.match(c.strip().lower()):
            expected_crc32 = f"{int(c.strip().lower(), 16):08x}"
        else:
            raise RequestError("mongrel_kv.crc32: invalid CRC32 format")

    req_sys_sha: Optional[str] = None
    if raw_mk.get("system_prompt_sha256") is not None:
        s = _check_safe_string(raw_mk["system_prompt_sha256"], "mongrel_kv.system_prompt_sha256", max_len=64).lower()
        if not _HEX64_RE.match(s):
            raise RequestError("mongrel_kv.system_prompt_sha256: expected 64 hex characters")
        req_sys_sha = s

    runtime_folded: Optional[bool] = config.runtime_oscar_rv_folded
    if raw_mk.get("runtime_oscar_rv_folded") is not None:
        rf = raw_mk["runtime_oscar_rv_folded"]
        if not isinstance(rf, bool):
            raise RequestError("mongrel_kv.runtime_oscar_rv_folded: must be a strict JSON boolean")
        if config.runtime_oscar_rv_folded is not None and rf is not config.runtime_oscar_rv_folded:
            raise RequestError("mongrel_kv: request runtime_oscar_rv_folded contradicts server runtime policy")
        runtime_folded = rf

    manifest_rel: Optional[str] = None
    if raw_mk.get("manifest_path") is not None:
        manifest_rel = _check_safe_string(raw_mk["manifest_path"], "mongrel_kv.manifest_path", max_len=4096)

    _, mk_sec, mk_mkkv, MongrelKVPage, Qwen4StatePage, CascadeStatePage = _import_mongrelkv()
    hmac_key = _load_hmac_key(config)

    # Operator-configured base_fingerprint is NEVER overridable by untrusted request fields.
    expected_base_fp_obj: Optional[dict[str, Any]] = None
    expected_vo_sha: Optional[str] = None
    if config.base_fingerprint_path:
        expected_base_fp_obj = _get_server_base_fingerprint(config, mk_sec)
    if raw_mk.get("base_fingerprint_path") is not None:
        if not config.allowed_dirs:
            raise RequestError("mongrel_kv.base_fingerprint_path requires --enable-mongrel-kv-dir")
        bfp_rel = _check_safe_string(raw_mk["base_fingerprint_path"], "mongrel_kv.base_fingerprint_path", max_len=4096)
        _, bfp_resolved = _resolve_in_allowlist(bfp_rel, config.allowed_dirs, mk_sec)
        req_bf_obj = _load_base_fingerprint(str(bfp_resolved), mk_sec)
        if expected_base_fp_obj is None:
            expected_base_fp_obj = req_bf_obj
        elif expected_base_fp_obj.get("vo_basis_sha256") != req_bf_obj.get("vo_basis_sha256") or (
            expected_base_fp_obj.get("is_oscar_rv_folded") is not req_bf_obj.get("is_oscar_rv_folded")
        ):
            raise RequestError("mongrel_kv: request base_fingerprint_path contradicts server base_fingerprint policy")
    if expected_base_fp_obj is not None:
        vo_val = expected_base_fp_obj.get("vo_basis_sha256")
        if isinstance(vo_val, str) and vo_val.strip():
            expected_vo_sha = vo_val.strip().lower()
        if "is_oscar_rv_folded" in expected_base_fp_obj and runtime_folded is not None:
            if expected_base_fp_obj["is_oscar_rv_folded"] is not runtime_folded:
                raise RequestError("mongrel_kv: base_fingerprint is_oscar_rv_folded does not match runtime weights")

    if messages is not None:
        try:
            eff_sys_prompt = mk_sec.extract_chat_system_prompt(messages)
        except mk_sec.MongrelKVError as exc:
            raise RequestError(f"mongrel_kv: {exc}") from None
    else:
        eff_sys_prompt = ""
    computed_sys_sha = mk_sec.compute_system_prompt_sha256(eff_sys_prompt)
    if req_sys_sha is not None and not hmac.compare_digest(computed_sys_sha, req_sys_sha):
        raise RequestError("mongrel_kv: request system_prompt_sha256 does not match effective system prompt")
    effective_sys_sha: Optional[str] = computed_sys_sha if (messages is not None or req_sys_sha is not None) else None

    state = config._state
    policy_digest = _compute_policy_digest(hmac_key, expected_base_fp_obj, runtime_folded)
    supports_precomp = _verify_supports_precomputed(mk_sec)
    raw_blob: bytes = b""
    summary: Optional[_VerifiedPageSummary] = None
    digest_cache_key: Any = None
    immutable_cache_key: Any = None
    imm_gen = 0
    cache_miss = False

    if page_path is not None:
        if not config.allowed_dirs:
            raise RequestError("mongrel_kv.page_path: disk page loading requires --enable-mongrel-kv-dir")
        rel = _check_safe_string(page_path, "mongrel_kv.page_path", max_len=4096)

        if config.immutable_page_cache:
            with state.lock:
                imm_gen = state.generation
                immutable_cache_key = (
                    tenant_id,
                    config.allowed_dirs,
                    rel,
                    manifest_rel or "",
                    policy_digest,
                    imm_gen,
                )
                cached_imm = state.immutable_cache.get(immutable_cache_key)
                if cached_imm is not None:
                    state.immutable_hits += 1
                    raw_blob, summary = cached_imm
                else:
                    state.immutable_misses += 1

        if summary is None:
            raw_blob, raw_manifest_bytes, manifest_label, raw_sidecar_bytes = _read_confined_bundle_raw_once(
                config.allowed_dirs, rel, manifest_rel, config.max_page_bytes, mk_sec
            )
            blob_sha256 = hashlib.sha256(raw_blob).hexdigest()
            blob_crc32 = zlib.crc32(raw_blob) & 0xFFFFFFFF
            mf_sha = hashlib.sha256(raw_manifest_bytes).hexdigest() if raw_manifest_bytes is not None else ""
            side_sha = hashlib.sha256(raw_sidecar_bytes).hexdigest() if raw_sidecar_bytes is not None else ""
            with state.lock:
                dig_gen = state.generation
                digest_cache_key = ("disk", blob_sha256, blob_crc32, mf_sha, side_sha, policy_digest, dig_gen)
                cached_sum = state.digest_cache.get(digest_cache_key)
                if cached_sum is not None:
                    state.digest_hits += 1
                    summary = cached_sum
                else:
                    state.digest_misses += 1
                    cache_miss = True

            if summary is None:
                manifest_obj: Optional[dict[str, Any]] = None
                try:
                    if raw_manifest_bytes is not None:
                        manifest_obj = mk_sec.parse_strict_json_object(
                            raw_manifest_bytes, manifest_label or "manifest.json"
                        )
                    page_obj = _parse_page_fast(raw_blob, mk_mkkv, mk_sec)
                    verify_kw: Dict[str, Any] = {
                        "manifest": manifest_obj,
                        "raw_sidecar_bytes": raw_sidecar_bytes,
                        "expected_crc32": None,
                        "expected_sha256": None,
                        "expected_system_prompt_sha256": None,
                        "expected_base_fingerprint": expected_vo_sha,
                        "hmac_key": hmac_key,
                    }
                    if supports_precomp:
                        verify_kw["precomputed_sha256"] = blob_sha256
                        verify_kw["precomputed_crc32"] = blob_crc32
                    blob_sha256, blob_crc32 = mk_sec.verify_page_security(raw_blob, page_obj, **verify_kw)
                except mk_sec.MongrelKVError as exc:
                    raise RequestError(f"mongrel_kv: {exc}") from None
                summary = _build_verified_summary(
                    page_obj,
                    blob_sha256,
                    blob_crc32,
                    manifest_obj,
                    MongrelKVPage=MongrelKVPage,
                    Qwen4StatePage=Qwen4StatePage,
                    CascadeStatePage=CascadeStatePage,
                )
    else:
        if not config.allow_inline:
            raise RequestError("mongrel_kv.page_b64: inline base64 payloads require --mongrel-kv-allow-inline")
        if hmac_key is not None or req_sys_sha is not None or expected_base_fp_obj is not None or runtime_folded is not None:
            raise RequestError(
                "mongrel_kv.page_b64: inline payloads cannot satisfy manifest/HMAC/provenance policy; use page_path"
            )
        b64_str = _check_safe_string(page_b64, "mongrel_kv.page_b64", max_len=(config.max_inline_bytes * 4) // 3 + 16)
        try:
            raw_blob = base64.b64decode(b64_str.encode("ascii"), validate=True)
        except Exception:
            raise RequestError("mongrel_kv.page_b64: invalid RFC 4648 base64 payload") from None
        if not raw_blob or len(raw_blob) > config.max_inline_bytes:
            raise RequestError(f"mongrel_kv.page_b64: decoded size {len(raw_blob)} outside [1, {config.max_inline_bytes}]")
        blob_sha256 = hashlib.sha256(raw_blob).hexdigest()
        blob_crc32 = zlib.crc32(raw_blob) & 0xFFFFFFFF
        with state.lock:
            dig_gen = state.generation
            digest_cache_key = ("inline", blob_sha256, blob_crc32, "", "", policy_digest, dig_gen)
            cached_sum = state.digest_cache.get(digest_cache_key)
            if cached_sum is not None:
                state.digest_hits += 1
                summary = cached_sum
            else:
                state.digest_misses += 1
                cache_miss = True
        if summary is None:
            try:
                page_obj = _parse_page_fast(raw_blob, mk_mkkv, mk_sec)
                verify_kw = {
                    "expected_crc32": None,
                    "expected_sha256": None,
                }
                if supports_precomp:
                    verify_kw["precomputed_sha256"] = blob_sha256
                    verify_kw["precomputed_crc32"] = blob_crc32
                blob_sha256, blob_crc32 = mk_sec.verify_page_security(raw_blob, page_obj, **verify_kw)
            except mk_sec.MongrelKVError as exc:
                raise RequestError(f"mongrel_kv: {exc}") from None
            summary = _build_verified_summary(
                page_obj,
                blob_sha256,
                blob_crc32,
                None,
                MongrelKVPage=MongrelKVPage,
                Qwen4StatePage=Qwen4StatePage,
                CascadeStatePage=CascadeStatePage,
            )

    assert summary is not None

    # Per-request checks (ALWAYS re-enforced on both cache hits and misses).
    _enforce_temporal_window(summary)

    # Strict provenance binding: NEVER accept manifest-less hybrid pages or unsigned top-level vo_basis_sha256.
    if expected_base_fp_obj is not None or runtime_folded is not None:
        if not summary.has_manifest:
            raise RequestError("mongrel_kv: base_fingerprint policy requires a verified sidecar manifest")
        if not summary.manifest_has_base_fingerprint:
            raise RequestError("mongrel_kv: manifest missing signed base_fingerprint object")
        if expected_vo_sha is not None:
            if not summary.manifest_vo_basis_sha256 or not hmac.compare_digest(
                summary.manifest_vo_basis_sha256, expected_vo_sha
            ):
                raise RequestError("mongrel_kv: manifest base_fingerprint.vo_basis_sha256 mismatch")
        if summary.manifest_is_oscar_rv_folded is None:
            raise RequestError("mongrel_kv: manifest.base_fingerprint.is_oscar_rv_folded must be a strict boolean")
        if expected_base_fp_obj is not None and "is_oscar_rv_folded" in expected_base_fp_obj:
            if summary.manifest_is_oscar_rv_folded is not expected_base_fp_obj["is_oscar_rv_folded"]:
                raise RequestError("mongrel_kv: manifest is_oscar_rv_folded mismatches server base_fingerprint")
        if runtime_folded is not None and summary.manifest_is_oscar_rv_folded is not runtime_folded:
            raise RequestError("mongrel_kv: manifest is_oscar_rv_folded mismatches runtime weights")

    if hmac_key is not None:
        if not summary.has_manifest:
            raise RequestError("mongrel_kv: HMAC policy requires a verified sidecar manifest")
        # Require cryptographic binding of .raw content_hash and combined checksum in signed manifest (spec/SECURITY.md §1.2).
        if not summary.manifest_has_hmac_binding:
            raise RequestError("mongrel_kv: signed manifest must bind .raw content_hash and combined checksum")

    # Request-specific digest & effective system prompt checks (NEVER bypassable via cache).
    if expected_sha256 is not None and not hmac.compare_digest(summary.page_sha256, expected_sha256):
        raise RequestError("mongrel_kv: SHA-256 mismatch")
    if expected_crc32 is not None and not hmac.compare_digest(f"{summary.page_crc32:08x}", expected_crc32):
        raise RequestError(f"mongrel_kv: CRC32 mismatch: got 0x{summary.page_crc32:08x}, expected 0x{expected_crc32}")
    if req_sys_sha is not None:
        if summary.manifest_system_prompt_sha256 is None:
            raise RequestError("mongrel_kv: page missing required system_prompt_sha256 in manifest")
        if not hmac.compare_digest(summary.manifest_system_prompt_sha256, req_sys_sha):
            raise RequestError("mongrel_kv: system_prompt_sha256 mismatch")
    if summary.manifest_system_prompt_sha256 is not None:
        if not hmac.compare_digest(computed_sys_sha, summary.manifest_system_prompt_sha256):
            raise RequestError(
                "mongrel_kv: effective system prompt SHA-256 does not match MongrelKV page system_prompt_sha256"
            )
        effective_sys_sha = computed_sys_sha

    captured_origin = summary.captured_token_origin
    fmt = summary.fmt
    n_tokens = summary.n_tokens
    is_sparse = summary.is_sparse_global_only

    if fmt == "MKKV":
        if not is_sparse and (pos_offset > 0 or captured_origin != 0):
            raise RequestError(
                "mongrel_kv: MKKV pages containing local SWA layers require pos_offset == 0 and captured_token_origin == 0"
            )
        if arch is not None and arch not in ("gemma4", ""):
            raise RequestError(f"mongrel_kv: MKKV pages are unsupported on architecture {arch!r}")
    elif fmt == "MHSP":
        if pos_offset != 0 or captured_origin != 0:
            raise RequestError("mongrel_kv: MHSP hybrid pages require pos_offset == 0 and captured_token_origin == 0")
        if arch is not None and arch not in ("qwen4", "qwen4_moe", ""):
            raise RequestError(f"mongrel_kv: MHSP pages are unsupported on architecture {arch!r}")
    else:
        raise RequestError("mongrel_kv: unsupported page format")

    # Admit validated page into digest / opt-in immutable caches ONLY after EVERY check succeeds (zero pollution on errors).
    if cache_miss and digest_cache_key is not None:
        with state.lock:
            if state.generation == digest_cache_key[-1]:
                state.digest_cache.put(digest_cache_key, summary, summary.memory_bytes)
    if config.immutable_page_cache and immutable_cache_key is not None and page_path is not None:
        with state.lock:
            if state.generation == imm_gen and state.immutable_cache.get(immutable_cache_key) is None:
                state.immutable_cache.put(
                    immutable_cache_key,
                    (raw_blob, summary),
                    len(raw_blob) + summary.memory_bytes,
                )

    salt_sys = effective_sys_sha or summary.manifest_system_prompt_sha256 or ""
    salt_bfp = expected_vo_sha or summary.manifest_vo_basis_sha256 or summary.mhsp_model_fingerprint_hex

    cache_salt = compute_cache_salt(
        [summary.page_sha256],
        tenant_id=tenant_id,
        pos_offset=pos_offset,
        system_prompt_sha256=salt_sys,
        base_fingerprint=salt_bfp,
    )

    plan = MongrelKvPlan(
        fmt=fmt,
        raw_bytes=raw_blob,
        page_sha256=summary.page_sha256,
        page_crc32=summary.page_crc32,
        n_tokens=n_tokens,
        pos_offset=pos_offset,
        captured_token_origin=captured_origin,
        is_sparse_global_only=is_sparse,
        cache_salt=cache_salt,
        tenant_id=tenant_id,
        system_prompt_sha256=salt_sys,
        base_fingerprint_sha256=salt_bfp,
    )
    return plan, cache_salt


def add_mongrel_kv_cli_args(sp: Any) -> None:
    """Register fail-closed MongrelKV CLI flags on a ``serve`` ArgumentParser."""
    g = sp.add_argument_group("MongrelKV external memory pages (opt-in; disabled by default)")
    g.add_argument(
        "--enable-mongrel-kv-dir",
        action="append",
        default=None,
        metavar="DIR",
        help="allowlist directory for MongrelKV binary page loading (MKKV/MHSP; repeatable; off by default)",
    )
    g.add_argument(
        "--mongrel-kv-hmac-key-file",
        default=None,
        metavar="FILE",
        help="secret key file for MongrelKV manifest HMAC-SHA256 verification (empty key fails closed)",
    )
    g.add_argument(
        "--mongrel-kv-base-fingerprint",
        default=None,
        metavar="FILE",
        help="companion mindfall_base_fingerprint.json declaring vo_basis_sha256 and is_oscar_rv_folded",
    )
    g.add_argument(
        "--mongrel-kv-allow-inline",
        action="store_true",
        default=False,
        help="permit opt-in bounded inline base64 MongrelKV page payloads (default off)",
    )
    g.add_argument(
        "--mongrel-kv-immutable-page-cache",
        action="store_true",
        default=False,
        help="opt-in bounded in-memory cache for content-addressed/immutable MongrelKV page paths (default off)",
    )


__all__ = [
    "MongrelKvConfig",
    "MongrelKvPlan",
    "add_mongrel_kv_cli_args",
    "compute_cache_salt",
    "escape_standard_cache_salt",
    "validate_mongrel_kv_request",
    "validate_no_thinking_fields",
]

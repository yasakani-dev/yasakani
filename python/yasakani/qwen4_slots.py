# SPDX-License-Identifier: Apache-2.0
"""Two conversations at once on one Qwen4 engine with a two-GPU layer split (serve --parallel 2).

The native engine holds the state of two conversations (``yskn_q4_slots_open``) and cuts a drafted round into three parts, so that
one GPU works for one conversation while the other GPU works for the other one.  Its calls must not overlap in time, so one thread
(:class:`SlotDriver`) makes all of them:

* every conversation has a :class:`SlotEngine`, a ``Qwen4Engine`` whose native functions are requests to that thread.  The
  generation loop of a request works on it as on an engine of its own, and blocks until its call is done;
* the order that keeps both GPUs busy is ``end(a) begin(a) back(b) end(b) begin(b) back(a)``.  After ``end(a)`` the thread waits a
  moment (``GRACE_S``) for the next call of ``a``: if ``back(b)`` went first, the draft of ``a`` would stand behind it and the
  front GPU would have nothing to do.  A late ``a`` only costs time, never another result;
* a long prompt is read in chunks, and the other conversation gets a round per chunk (the chunk hook).  Chunks are shorter while it
  generates.  Two long prompts are read one after the other (taking turns would only make both late); one that has less left to
  read goes first, at a chunk boundary.

A cancel belongs to one conversation: a mark on its lane, looked at before each round and at each chunk.  The cancel flag of the
native engine is never set.  An error of the GPU ends both conversations and the server (``SlotDriver.fatal``).
"""
from __future__ import annotations

import ctypes as C
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import qwen4_native as qn
from .conv_cache import ConvCache

GRACE_S = 0.003            # how long a conversation may take between the end of its round and its next call
CHUNK_SHARED = 256         # rows of a prompt chunk while the other conversation generates
CHUNK_ALONE = 0            # ... and while it does not (0: the engine's own size)
ACTIVE_S = 0.25            # a conversation that made a call this long ago still counts as generating
N_SLOTS = 2

I32, U64, P = C.c_int32, C.c_uint64, C.c_void_p
PI32 = C.POINTER(I32)
HOOK = C.CFUNCTYPE(I32, P, I32)
SLOT_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_slots_open": ([P, I32], I32),
    "yskn_q4_slot_select": ([P, I32], I32),
    "yskn_q4_round_begin": ([P, I32, I32, I32, I32, PI32], I32),
    "yskn_q4_round_back": ([P, I32], I32),
    "yskn_q4_round_end": ([P, I32, PI32, I32, PI32, I32, C.POINTER(qn.Qwen4DraftOut)], I32),
    "yskn_q4_prefill_part": ([P, I32, PI32, I32, I32, PI32, PI32], I32),
    "yskn_q4_set_chunk_hook": ([P, P, P, I32], I32),
}
_CLEARS_CANCEL = ("yskn_q4_reset", "yskn_q4_truncate")
IDLE, BEGUN, BACK = 0, 1, 2


def slot_functions(lib: Any) -> Optional[Dict[str, Any]]:
    """The native functions for two conversations, or None when the library has none."""
    out: Dict[str, Any] = {}
    for name, (argtypes, restype) in SLOT_SIGNATURES.items():
        f = getattr(lib.dll, name, None)
        if f is None:
            return None
        if isinstance(f, C._CFuncPtr) and not getattr(f, "_mock_fixed_sig", False):
            f.argtypes, f.restype = argtypes, restype
        out[name] = f
    return out


class _Call:
    """One native call a request thread waits for."""

    __slots__ = ("kind", "name", "args", "rc", "error", "done", "fed", "seq")

    def __init__(self, kind: str, name: str, args: tuple):
        self.kind, self.name, self.args = kind, name, args
        self.rc, self.error, self.fed, self.seq = 0, "", 0, 0
        self.done = threading.Event()

    @property
    def left(self) -> int:
        return int(self.args[2]) - self.fed                  # prefill(handle, ids, n, out)


class _Lane:
    """What the driver knows of one conversation."""

    __slots__ = ("i", "call", "state", "round", "cancelled", "last", "error")

    def __init__(self, i: int):
        self.i = i
        self.call: Optional[_Call] = None                    # made by the request thread, not started
        self.state = IDLE
        self.round: Optional[_Call] = None                   # the step_draft whose round is on the GPUs
        self.cancelled = False
        self.last = -1e9                                     # when it last made or finished a call
        self.error = ""


class SlotDriver:
    def __init__(self, base: Any, *, grace_s: float = GRACE_S, chunk_shared: int = CHUNK_SHARED,
                 clock: Callable[[], float] = time.monotonic):
        fns = slot_functions(base.lib)
        if fns is None:
            raise qn.Qwen4Error("this Qwen4 engine library cannot hold two conversations")
        self.base, self.h, self.fn, self.raw = base, base._handle, fns, base._f
        self.grace_s, self.chunk_shared, self.clock = float(grace_s), int(chunk_shared), clock
        rc = int(fns["yskn_q4_slots_open"](self.h, N_SLOTS))
        if rc != qn.STATUS_OK:
            raise qn.Qwen4Error("two conversations: " + (base.lib.last_error() or "code %d" % rc), status=rc)
        self.lanes = [_Lane(i) for i in range(N_SLOTS)]
        self.cv = threading.Condition()
        self.fatal = ""                                      # an error after which nothing runs any more
        self.stopping = False
        self.stats = dict(rounds=0, rounds_shared=0, late=0, pauses=0, calls=0)
        self._begun: List[_Lane] = []                        # lanes with a round begun and not queued on the back GPU, oldest first
        self._seq = 0
        self._reading: Optional[Tuple[_Lane, _Call]] = None
        self._rows = CHUNK_ALONE
        self._read_from = 0
        self._hook_error: Optional[BaseException] = None
        self._in_call = False                                # a call of one conversation runs (it may read tokens again itself)
        self._hook = HOOK(self._on_chunk)
        self._hook_ptr = C.cast(self._hook, P)
        self.thread = threading.Thread(target=self._run, name="yasakani-qwen4-engine", daemon=True)
        self.thread.start()

    # ---- request threads ------------------------------------------------------------------------------------------------
    def submit(self, i: int, name: str, args: tuple) -> int:
        kind = {"yskn_q4_step_draft": "step", "yskn_q4_prefill": "prefill"}.get(name, "call")
        call = _Call(kind, name, args)
        lane = self.lanes[i]
        with self.cv:
            if self.fatal or self.stopping:
                lane.error = self.fatal or "the engine is closed"
                return qn.STATUS_ERR_INTERNAL
            if lane.call is not None or lane.round is not None:
                raise RuntimeError("two calls of one conversation at a time")
            self._seq += 1
            call.seq = self._seq
            lane.call, lane.last = call, self.clock()
            self.cv.notify_all()
        call.done.wait()
        lane.error = call.error
        return call.rc

    def cancel(self, i: int) -> None:
        with self.cv:
            self.lanes[i].cancelled = True
            self.cv.notify_all()

    def close(self) -> None:
        with self.cv:
            self.stopping = True
            for lane in self.lanes:
                lane.cancelled = True
            self.cv.notify_all()
        if threading.current_thread() is not self.thread:
            self.thread.join(timeout=30.0)

    @property
    def stopped(self) -> bool:
        return not self.thread.is_alive()

    # ---- the engine thread ----------------------------------------------------------------------------------------------
    def _run(self) -> None:
        try:
            while True:
                with self.cv:
                    while not (self.stopping or self._work()):
                        self.cv.wait()
                    if self.stopping or self.fatal:
                        break
                self._turn()
        except BaseException as ex:                          # noqa: BLE001 - nobody may wait for a thread that is gone
            self._die("the engine thread failed: %s: %s" % (type(ex).__name__, ex))
        finally:
            with self.cv:
                why = self.fatal or "the engine is closed"
                calls = [c for lane in self.lanes for c in (lane.call, lane.round) if c is not None]
                for lane in self.lanes:
                    lane.call = lane.round = None
            for c in calls:
                c.rc, c.error = qn.STATUS_ERR_INTERNAL, why
                c.done.set()

    def _work(self) -> bool:
        return bool(self.fatal) or any(lane.call is not None or lane.state != IDLE for lane in self.lanes)

    def _die(self, why: str) -> None:
        with self.cv:
            self.fatal = self.fatal or why
            self.cv.notify_all()

    def _turn(self) -> None:
        """One step of the order in the module's text."""
        back = next((lane for lane in self.lanes if lane.state == BACK), None)
        if back is not None:
            self._end(back)
            # The round of the other one begins first, then the next one of this one: only then do the two overlap.  Without the
            # wait each would begin after the end of the other for ever.
            for lane in self._waiting("call", "step"):
                if lane is not back and not self.fatal:
                    self._start(lane)
            if self._begun and not self.fatal:
                self._grace(back)
            return
        for lane in self._waiting("call", "step"):
            self._start(lane)
        if self.fatal:
            return
        reads = self._waiting("prefill")
        if reads:
            self._read(min(reads, key=lambda lane: (lane.call.left, lane.call.seq)))
            return
        if self._begun:
            self._back(self._begun[0])

    def _waiting(self, *kinds: str) -> List[_Lane]:
        with self.cv:
            lanes = [lane for lane in self.lanes if lane.call is not None and lane.call.kind in kinds]
            return sorted(lanes, key=lambda lane: lane.call.seq)

    def _finish(self, lane: _Lane, call: _Call, rc: int) -> None:
        call.rc = rc                                         # a status, or the value of a call that returns one
        bad = isinstance(rc, int) and rc < 0
        if bad:
            call.error = call.error or self.base.lib.last_error() or ""      # the text belongs to this thread
        with self.cv:
            if lane.call is call:
                lane.call = None
            if lane.round is call:
                lane.round = None
            lane.last = self.clock()
        if bad and rc == qn.STATUS_ERR_CUDA:
            self._die("GPU error: " + (call.error or call.name))
        call.done.set()

    def _start(self, lane: _Lane) -> None:
        """Run the call a lane waits with (not a prefill): a round is begun, anything else is done at once."""
        call = lane.call
        if call.kind == "step":
            if lane.cancelled:
                call.error = "Cancelled"
                return self._finish(lane, call, qn.STATUS_ERR_CANCELLED)
            _h, tok, max_draft, stop_ptr, n_stop, out_ptr, max_out, info = call.args
            begun = I32(0)
            rc = int(self.fn["yskn_q4_round_begin"](self.h, lane.i, tok, max_draft, max_out, C.byref(begun)))
            if rc != qn.STATUS_OK:
                return self._finish(lane, call, rc)
            if begun.value:
                with self.cv:
                    lane.call, lane.round, lane.state = None, call, BEGUN
                    self.stats["rounds"] += 1
                    self.stats["rounds_shared"] += bool(self._begun)
                self._begun.append(lane)
                return None
        self.stats["calls"] += 1
        rc = int(self.fn["yskn_q4_slot_select"](self.h, lane.i))
        if rc == qn.STATUS_OK:
            if call.name in _CLEARS_CANCEL:
                lane.cancelled = False
            self._in_call = True
            try:
                rc = self.raw[call.name](*call.args)
            finally:
                self._in_call = False
        return self._finish(lane, call, rc)

    def _back(self, lane: _Lane) -> None:
        self._begun.remove(lane)
        rc = int(self.fn["yskn_q4_round_back"](self.h, lane.i))
        lane.state = BACK if rc == qn.STATUS_OK else IDLE
        if rc != qn.STATUS_OK:
            self._finish(lane, lane.round, rc)

    def _end(self, lane: _Lane) -> None:
        call = lane.round
        _h, _tok, _max_draft, stop_ptr, n_stop, out_ptr, max_out, info = call.args
        rc = int(self.fn["yskn_q4_round_end"](self.h, lane.i, stop_ptr, n_stop, out_ptr, max_out, info))
        lane.state = IDLE
        self._finish(lane, call, rc)

    def _grace(self, lane: _Lane) -> None:
        """The next calls of a conversation whose round has just ended, before the other one takes the back GPU."""
        for _ in range(16):                                  # a call that is not a round gives it another moment
            end = self.clock() + self.grace_s
            with self.cv:
                while lane.call is None:
                    left = end - self.clock()
                    if left <= 0 or self.stopping:
                        self.stats["late"] += 1
                        return
                    self.cv.wait(left)
                call = lane.call
            if call.kind == "prefill":
                return
            self._start(lane)
            if call.kind == "step" or self.fatal:
                return

    # ---- a prompt -------------------------------------------------------------------------------------------------------
    def _read(self, lane: _Lane) -> None:
        call = lane.call
        if lane.cancelled:
            call.error = "prefill cancelled"
            return self._finish(lane, call, qn.STATUS_ERR_CANCELLED)
        _h, ids, _n, out = call.args
        ids = C.cast(C.cast(ids, P).value + 4 * call.fed, PI32)
        fed, tok = I32(0), I32(0)
        self._reading, self._hook_error = (lane, call), None
        self.fn["yskn_q4_slot_select"](self.h, lane.i)
        self._read_from = int(self.raw["yskn_q4_position"](self.h))
        self._set_rows(self._wanted_rows())
        rc = int(self.fn["yskn_q4_prefill_part"](self.h, lane.i, ids, call.left, int(call.fed > 0), C.byref(fed), C.byref(tok)))
        self._reading = None
        if self._hook_error is not None:
            raise self._hook_error
        call.fed += int(fed.value)
        if rc == qn.STATUS_OK and call.left > 0:
            self.stats["pauses"] += 1                        # it goes on when the shorter prompt has been read
            return None
        if rc == qn.STATUS_OK:
            C.cast(out, PI32)[0] = tok.value
        return self._finish(lane, call, rc)

    def _wanted_rows(self) -> int:
        lane = self._reading[0]
        now = self.clock()
        busy = any(o is not lane and (o.state != IDLE or (o.call is not None and o.call.kind != "prefill")
                                      or (o.call is None and now - o.last < ACTIVE_S)) for o in self.lanes)
        return self.chunk_shared if busy else CHUNK_ALONE

    def _set_rows(self, rows: int) -> None:
        self._rows = rows
        rc = int(self.fn["yskn_q4_set_chunk_hook"](self.h, self._hook_ptr, None, rows))
        if rc != qn.STATUS_OK:
            raise RuntimeError("set_chunk_hook: %s" % self.base.lib.last_error())

    def _on_chunk(self, _user: Any, phase: int) -> int:
        """Called by the engine inside prefill_part, on the engine thread.  0: go on, 1: cancel, 2: pause."""
        if self._in_call or self._reading is None:
            return 0
        try:
            lane, call = self._reading
            other = self.lanes[1 - lane.i]
            if phase == 0:
                if other.state == BACK:
                    self._end(other)
                    self._grace(other)
                elif other.call is not None and other.call.kind != "prefill":
                    first = other.call.kind
                    self._start(other)
                    if first == "call" and not self.fatal:
                        self._grace(other)
            else:
                if other.state == IDLE and other.call is not None and other.call.kind != "prefill":
                    self._start(other)
                if other.state == BEGUN and not self.fatal:
                    self._back(other)
                rows = self._wanted_rows()
                if rows != self._rows:
                    self._set_rows(rows)
            if self.fatal or self.stopping or lane.cancelled:
                return 1
            with self.cv:
                new = other.call
            if phase == 1 and new is not None and new.kind == "prefill":
                self.fn["yskn_q4_slot_select"](self.h, lane.i)
                if new.left < call.left - self._read_so_far():
                    return 2
            return 0
        except BaseException as ex:                          # noqa: BLE001 - must not pass through the C frames
            self._hook_error = ex
            return 1

    def _read_so_far(self) -> int:
        """The tokens this prefill_part has read by now (its conversation is live here)."""
        return max(0, int(self.raw["yskn_q4_position"](self.h)) - self._read_from)


class _LaneLib:
    """``Qwen4NativeLib`` with the error text of one conversation (the native text belongs to the engine thread)."""

    def __init__(self, lib: Any, lane: _Lane):
        self._lib, self._lane = lib, lane

    def last_error(self) -> str:
        return self._lane.error

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lib, name)


class SharedConvCache(ConvCache):
    """A :class:`ConvCache` used by the threads of two conversations."""

    def __init__(self, *a: Any, **kw: Any):
        self._mutex = threading.RLock()
        super().__init__(*a, **kw)


def _locked(name: str) -> Callable:
    base = getattr(ConvCache, name)

    def call(self: SharedConvCache, *a: Any, **kw: Any) -> Any:
        with self._mutex:
            return base(self, *a, **kw)
    call.__name__, call.__doc__ = name, base.__doc__
    return call


for _name in ("used_bytes", "saved_tokens", "status", "close", "invalidate", "find", "save", "restore", "switch"):
    setattr(SharedConvCache, _name, _locked(_name))


class SlotEngine(qn.Qwen4Engine):
    """One of the conversations of a :class:`SlotGroup`: the engine as the generation loop knows it."""

    def __init__(self, base: Any, driver: SlotDriver, i: int):  # noqa: super().__init__ opens an engine
        self.__dict__.update(base.__dict__)
        self.slot, self._driver = i, driver
        self.lib = _LaneLib(base.lib, driver.lanes[i])
        self._f = {name: self._remote(name) for name in base._f}
        self._f["yskn_q4_cancel"] = lambda _h: driver.cancel(i) or qn.STATUS_OK
        self._lock = threading.RLock()
        self._cancelled = self._had_cancel = self._doubtful = False
        self._reset_error = None
        self._fed_ids: List[int] = []
        self._prompt_boundary = 0
        self._fed_mm_sig = None
        self._last_pred = None
        self._logits_buf = self._logits_buf.copy()
        self._conv_cache = None
        self.last_used = 0.0

    def _remote(self, name: str) -> Callable:
        driver, i = self._driver, self.slot
        return lambda *args: driver.submit(i, name, args)

    def common_prefix(self, ids: Sequence[int]) -> int:
        """The tokens of ``ids`` this conversation begins with."""
        fed = self._fed_ids
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        n = min(len(fed), len(ids))
        if n and fed[:n] == ids[:n]:
            return n
        lo, hi = 0, n                                        # the first difference by halves: slices compare fast
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fed[lo:mid] == ids[lo:mid]:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def close(self) -> None:
        """The conversation goes; the engine stays until the group closes."""
        self.cancel()

    def __del__(self) -> None:
        pass


class SlotGroup:
    """The engine and its conversations, as :func:`cli_common.run_serve` closes them."""

    dynamic_kv = False

    def __init__(self, base: Any, **kw: Any):
        self.base = base
        self.driver = SlotDriver(base, **kw)
        self.engines = [SlotEngine(base, self.driver, i) for i in range(N_SLOTS)]
        if sys.getswitchinterval() > 0.001:                  # the engine thread must not wait 5 ms for a busy Python thread
            sys.setswitchinterval(0.001)

    @property
    def fatal(self) -> str:
        return self.driver.fatal

    def attach_conv_cache(self, mib: int) -> bool:
        if mib <= 0 or not self.base.supports_state:
            return False
        cache = SharedConvCache(int(mib) << 20)
        return all([e.attach_conv_cache(cache) for e in self.engines])

    def status(self) -> Dict[str, Any]:
        return dict(self.driver.stats)

    def cancel(self) -> None:
        for e in self.engines:
            e.cancel()

    def close(self) -> None:
        self.driver.close()
        cache, self.engines[0]._conv_cache = self.engines[0].conv_cache, None
        for e in self.engines:
            e._conv_cache, e._handle = None, None
        if self.driver.stopped:                              # else a native call hangs: freeing under it would crash
            if cache is not None:
                cache.close()
            self.base.close()

# On-demand KV for Qwen4 (CUDA, RotG4)

Set `YSKN_Q4_DYNAMIC_KV=1` before loading the model. Use the Python package
and `yskn_qwen4` library from the same build. Unset the variable or set
it to `0` to use the default fixed allocations. An explicit request needs
a CUDA device with virtual memory management, RotG4, and the new library.
The planner still budgets for the full context. This option does not
increase the model's context limit.

The engine reserves addresses for `max_ctx` but maps physical pages only
as needed. The stride between the two KV heads and the snapshot geometry
stay fixed. This keeps the addresses that CUDA Graphs capture valid across
changes to the physical backing. It does not change the attention kernels.
The K/V payloads, scales and sparse index grow before use, including all
eight positions of a speculative verification tile and the full prefix
of a restored snapshot. The ring, sinks, recurrent state, score scratch,
weights, PLE and drafter remain allocated.

## Example

With `YSKN_Q4_DYNAMIC_KV=1` and a CUDA build of `yskn_qwen4`, run this
from a Python environment with the matching package. Replace the paths
with your Qwen4 files. This probes backing memory without a long prefill.
Only run the full reservation if there is room for the entire cache.

```python
from yasakani.qwen4_native import Qwen4Engine

with Qwen4Engine("weights.yskn", "qwen4.ple8", dll="path/to/library",
                 max_ctx=1048576, kv_mode="rotg4") as engine:
    engine.prefill([1000, 1001, 1002])
    before = engine.get_logits()
    print(engine.kv_control(reserve_to=1048576))
    print(engine.kv_control(limit=131072))
    print(engine.kv_control(reserve_to=131072))
    print(engine.kv_control(limit=1048576))
    assert engine.position() == 3
    assert before.tobytes() == engine.get_logits().tobytes()
```

`kv_control()` reports layout capacity, active limit, live position,
mapped KV bytes including padding, and total engine VRAM accounting.
`limit=N` trims unused pages down to the live prefix, **not** to N.
Relaxing the limit does not preallocate the difference. `reserve_to=N`
optionally backs a prefix without advancing the position. Both changes
must be serialized with inference, between complete requests. No HTTP
control or automatic policy is installed. Reset releases the backing;
truncate and restore can release unused pages. Mapping granularity
depends on the device, so short prefixes can cost more than their packed
size. There is extra synchronization at page changes.

The engine refuses a limit below the live prefix. An oversized snapshot
can be restored on the same load after relaxing the limit. Memory that
was free at load time might no longer be available when the prefix
grows. A failed growth rolls back the newly acquired pages.
`YSKN_Q4_ERR_KV_RESERVE` means the native call did not commit tokens;
it cannot undo a previous reset, conversation switch or completed step.
If unmapping fails, close and reload the engine.

## Tests

From a CMake build with `YSKN_WITH_QWEN4=ON` and `BUILD_TESTING=ON`,
run `test_q4_kv_pages` for head boundaries, partial allocation failure
and lazy regrowth. Build and run the optional `test_q4_kv_cuda` target
on a CUDA GPU to exercise graph replay after unmapping and remapping.
It uses roughly one full attention layer, without model files.
From `python/`, `python -m unittest tests.test_qwen4_dynamic_kv` checks
admission and fallback behavior without a GPU.

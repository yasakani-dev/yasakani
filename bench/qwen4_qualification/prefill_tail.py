"""Compare CUDA prefill to explicit aligned chunks on the same tokens."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np

from yasakani.qwen4_native import Qwen4Engine


def run(engine, tokens, n, cuts):
    engine.reset()
    start = time.perf_counter_ns()
    offset = 0
    for stop in (*cuts, n):
        prediction = engine.prefill(tokens[offset:stop])
        offset = stop
    elapsed = (time.perf_counter_ns() - start) / 1e6
    first = engine.get_logits().copy()
    following = engine.step(tokens[n], use_graph=False)
    rows = np.stack((first, engine.get_logits()))
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite logits")
    return (prediction, following), rows, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("weights")
    parser.add_argument("ple")
    args = parser.parse_args()
    data = Path(__file__).with_name("tokens.json").read_bytes()
    tokens = json.loads(data)
    print("library", hashlib.sha256(args.library.read_bytes()).hexdigest(),
          "tokens", hashlib.sha256(data).hexdigest(), flush=True)
    failed = False
    with Qwen4Engine(args.weights, args.ple, dll=args.library.resolve(),
                     ple_mode="mmap", max_ctx=4096, use_graph=False) as engine:
        run(engine, tokens, 1600, ())
        for n, cuts in [(512, ()), (513, (448,)), (514, (448,)),
                        (519, (448,)), (543, (448,)), (575, (448,)),
                        (576, (512,)), (1025, (512, 960)), (1087, (512, 960)),
                        (1088, (512, 1024)), (1537, (512, 1024, 1472))]:
            expected, ref, _ = run(engine, tokens, n, cuts)
            samples = []
            for _ in range(5):
                ids, rows, ms = run(engine, tokens, n, ())
                samples.append(ms)
                if ids != expected or rows.tobytes() != ref.tobytes():
                    failed = True
            print(n, ids, expected, np.max(np.abs(rows - ref), axis=1).tolist(),
                  "median_ms", round(statistics.median(samples), 3), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

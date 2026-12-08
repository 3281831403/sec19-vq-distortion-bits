"""Deterministic benchmark for sec19-vq-distortion-bits.

Runs one workload at the chosen scale, prints the current quality and
serialized size and compares both against the acceptance thresholds.
"""

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import vqdist as mod

QUALITY_MIN = 0.85
SIZE_MAX = 900

def make_workload(seed, dim=5, corpus=180, nq=64, profile="base"):
    rnd = random.Random(seed)
    if profile == "skew":

        def draw():
            value = rnd.random()
            return value * value
    elif profile == "triangular":

        def draw():
            return (rnd.random() + rnd.random()) / 2.0
    else:

        def draw():
            return rnd.random()

    samples = [[draw() for _ in range(dim)] for _ in range(corpus)]
    queries = [[draw() for _ in range(dim)] for _ in range(nq)]
    return {"samples": samples, "queries": queries, "truth": queries}


def quality_of(preds, truth):
    total = 0.0
    count = 0
    for pred, wanted in zip(preds, truth):
        for p, t in zip(pred, wanted):
            total += (p - t) ** 2
            count += 1
    if not count:
        return 1.0
    mse = total / count
    return max(0.0, 1.0 - mse / 0.05)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    dim = len(workload["queries"][0]) if workload["queries"] else 0
    for vector in preds:
        assert isinstance(vector, (list, tuple)) and len(vector) == dim, "wrong vector width"
        for value in vector:
            assert isinstance(value, float) and -0.2 <= value <= 1.2, "invalid component"


SCENES = {
    "small": {'dim': 4, 'corpus': 60, 'nq': 32},
    "large": {'dim': 8, 'corpus': 240, 'nq': 64},
}


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())

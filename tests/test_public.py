"""Public acceptance tests for sec19-vq-distortion-bits.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it and scores through the restored copy.  Functional checks run
first; the two objectives are then asserted together: the quality floor and
the serialized size ceiling.
"""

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


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_vector_rebuild():
    assert_balanced(1901, dim=8, corpus=180)


def test_eight_dim_rebuild():
    assert_balanced(1902, dim=8, corpus=240)


def test_seven_dim_rebuild():
    assert_balanced(1903, dim=7, corpus=140)


def test_range_roundtrip():
    workload = make_workload(1904, dim=8, corpus=200)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_triangular_values():
    assert_balanced(1905, dim=8, corpus=160, profile='triangular')


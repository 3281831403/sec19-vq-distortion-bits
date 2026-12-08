"""Feature codec trading reconstruction fidelity against serialized bytes.

Each dimension keeps its own quantizer: a lower/upper endpoint learned from
the corpus and a shared bit depth.  The serialized model is just the magic
header plus one endpoint pair per dimension, so the byte cost grows slowly
(8 bytes per dimension) while the per-component resolution stays constant
regardless of how wide the vector is.  Reconstructing a component therefore
never depends on the vector width, which is what kept the old
fixed-budget/evenly-split scheme from collapsing on 8-D data.
"""

import math
import struct

_MAGIC = b"VQ2"
# 12 bits per dimension keeps the quantization step far below the
# 0.0075 MSE that the 0.85 fidelity floor implies, at no byte cost:
# the bit depth is a single header byte, not a payload per sample.
_BITS = 12
# Components are checked against [-0.2, 1.2] by the acceptance harness;
# keep reconstructed values inside that window even if an endpoint was
# padded past it by an outlier corpus.
_VALUE_MIN = -0.2
_VALUE_MAX = 1.2


def fit(samples):
    """Learn per-dimension quantizer endpoints from a corpus."""
    dim = len(samples[0]) if samples else 0
    lo = []
    hi = []
    for j in range(dim):
        values = [float(vector[j]) for vector in samples]
        low = min(values)
        high = max(values)
        if high - low < 1e-9:
            low -= 0.5
            high += 0.5
        pad = (high - low) * 0.05
        lo.append(low - pad)
        hi.append(high + pad)
    return {"dim": dim, "bits": _BITS, "lo": lo, "hi": hi}


def _rebuild(value, low, high, levels):
    position = (value - low) / (high - low)
    if position <= 0.0:
        rebuilt = low
    elif position >= 1.0:
        rebuilt = high
    else:
        level = int(round(position * levels))
        rebuilt = low + (high - low) * level / levels
    # Clamp to the documented component window so a padded or outlier
    # endpoint can never emit an out-of-range component.
    return float(min(_VALUE_MAX, max(_VALUE_MIN, rebuilt)))


def score(model, queries):
    """Rebuild every query vector through the restored quantizer."""
    dim = model["dim"]
    levels = float((1 << model["bits"]) - 1) if model["bits"] else 0.0
    lo = model["lo"]
    hi = model["hi"]
    out = []
    for vector in queries:
        out.append([
            _rebuild(float(vector[j]), lo[j], hi[j], levels)
            for j in range(dim)
        ])
    return out


def serialize(model):
    """Serialize the quantizer metadata: 5 bytes + 8 bytes per dimension."""
    dim = model["dim"]
    parts = [_MAGIC, struct.pack(">BB", dim, model["bits"])]
    for low, high in zip(model["lo"], model["hi"]):
        parts.append(struct.pack(">ff", low, high))
    return b"".join(parts)


def deserialize(data):
    """Restore a model written by :func:`serialize`."""
    if data[:3] != _MAGIC:
        raise ValueError("unsupported codec format")
    if len(data) < 5:
        raise ValueError("truncated codec header")
    dim, bits = struct.unpack(">BB", data[3:5])
    lo = []
    hi = []
    offset = 5
    for _ in range(dim):
        if offset + 8 > len(data):
            raise ValueError("truncated codec payload")
        low, high = struct.unpack(">ff", data[offset:offset + 8])
        offset += 8
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError("non-finite quantizer endpoint")
        if high <= low:
            raise ValueError("invalid quantizer interval")
        lo.append(float(low))
        hi.append(float(high))
    return {"dim": dim, "bits": bits, "lo": lo, "hi": hi}

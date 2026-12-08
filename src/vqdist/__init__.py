"""Fixed-budget feature codec (initial implementation).

The codec spends a fixed number of bits per vector, splitting them evenly
across dimensions.  Low dimensions get fine steps; higher dimensions get
coarse ones.
"""

import struct

_MAGIC = b"VQ1"
_BITS = 12


def fit(samples):
    dim = len(samples[0]) if samples else 0
    bits = max(1, _BITS // dim) if dim else 1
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
    return {"dim": dim, "bits": bits, "lo": lo, "hi": hi}


def _rebuild(value, low, high, levels):
    position = (value - low) / (high - low)
    if position <= 0.0:
        return low
    if position >= 1.0:
        return high
    level = int(round(position * levels))
    return low + (high - low) * level / levels


def score(model, queries):
    dim = model["dim"]
    levels = float((1 << model["bits"]) - 1)
    lo = model["lo"]
    hi = model["hi"]
    out = []
    for vector in queries:
        out.append([_rebuild(float(vector[j]), lo[j], hi[j], levels) for j in range(dim)])
    return out


def serialize(model):
    parts = [_MAGIC, struct.pack(">BB", model["dim"], model["bits"])]
    for low, high in zip(model["lo"], model["hi"]):
        parts.append(struct.pack(">dd", low, high))
    return b"".join(parts)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported codec format")
    dim, bits = struct.unpack(">BB", data[3:5])
    lo = []
    hi = []
    offset = 5
    for _ in range(dim):
        low, high = struct.unpack(">dd", data[offset:offset + 16])
        offset += 16
        lo.append(low)
        hi.append(high)
    return {"dim": dim, "bits": bits, "lo": lo, "hi": hi}

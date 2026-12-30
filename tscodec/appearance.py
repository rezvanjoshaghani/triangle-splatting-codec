"""Appearance: the SH color and sigma, transformed on the octree of the decoded triangles and quantized with one step."""

import io
import json

import numpy as np

from . import arithmetic, huffman
from .octree import forward, inverse

# An orthonormal color frame: the gray axis, red minus blue, and green minus magenta.
_GRAY = np.ones(3) / np.sqrt(3.0)
_RED_BLUE = np.array([1.0, 0.0, -1.0]) / np.sqrt(2.0)
TO_GRAY = np.stack([_GRAY, _RED_BLUE, np.cross(_GRAY, _RED_BLUE)])
TO_RGB = np.linalg.inv(TO_GRAY)

ARRAY_OVERHEAD = 300  # approximate bytes that one more array adds to the archive


def _sub_attributes(sh_count):
    """The gray and the chroma coefficients of each SH degree: (name, SH coefficients, color channels)."""
    degree = 0
    while degree**2 < sh_count:
        coefficients = slice(degree**2, (degree + 1) ** 2)
        yield f"gray_{degree}", coefficients, slice(0, 1)
        yield f"chroma_{degree}", coefficients, slice(1, 3)
        degree += 1
    if degree**2 != sh_count:
        raise ValueError(f"{sh_count} SH coefficients do not fill whole degrees")


def _smallest_int(values):
    return values.astype(np.min_scalar_type(int(values.max(initial=0))))


def _forms(values, level, gray):
    """The four lossless forms of a sub-attribute."""
    yield "dense", {"values": values}
    nonzero = np.flatnonzero(values.any(axis=1))
    yield "zero_rows", {"skipped": _smallest_int(np.diff(nonzero, prepend=-1) - 1), "rows": values[nonzero]}
    yield "huffman", dict(zip(("bits", "symbols", "lengths"), huffman.encode(values)))
    yield "arithmetic", {"bits": np.frombuffer(arithmetic.encode(values, level, gray), dtype=np.uint8)}


def _read_form(form, arrays, shape, level, gray):
    if form == "dense":
        return arrays["values"]
    if form == "zero_rows":
        values = np.zeros(shape, dtype=np.int32)
        values[np.cumsum(arrays["skipped"].astype(np.int64) + 1) - 1] = arrays["rows"]
        return values
    if form == "huffman":
        return huffman.decode(arrays["bits"], arrays["symbols"], arrays["lengths"], shape)
    if form == "arithmetic":
        return arithmetic.decode(arrays["bits"].tobytes(), shape, level, gray)
    raise ValueError(f"unknown form {form!r}")


def encode(model, tree, step):
    """``model`` has its triangles in canonical order. Returns the segment."""
    count = len(model)
    color = np.concatenate([model.features_dc, model.features_rest], axis=1).astype(np.float64) @ TO_GRAY.T
    blocks = {name: color[:, k, c].reshape(count, -1).astype(np.float32) for name, k, c in _sub_attributes(color.shape[1])}
    blocks["sigma"] = model.sigma.reshape(count, 1)
    del color
    archive, forms, gray = {}, {}, None
    for name, block in blocks.items():
        coefficients = np.rint(forward(tree, block) / step)
        if not np.isfinite(coefficients).all() or np.abs(coefficients).max() >= 1 << 30:
            raise ValueError(f"{name}: a coefficient is not finite or is too large for the step {step}")
        values = coefficients.astype(np.int32)
        if name.startswith("gray"):
            gray = values[:, 0].copy()  # the context of the chroma group of the same degree, which comes next
        best = None
        for form, arrays in _forms(values, tree.level, gray if name.startswith("chroma") else None):
            size = sum(array.nbytes + ARRAY_OVERHEAD for array in arrays.values())
            if best is None or size < best[0]:
                best = size, form, arrays
        forms[name] = best[1]
        archive.update({f"{name}.{part}": array for part, array in best[2].items()})
    buffer = io.BytesIO()
    np.savez_compressed(buffer, info=np.array(json.dumps({"step": step, "forms": forms})), **archive)
    return buffer.getvalue()


def decode(segment, tree, sh_count):
    """Returns the SH coefficients ``[N, sh_count, 3]`` in RGB and sigma ``[N, 1]``."""
    archive = np.load(io.BytesIO(segment), allow_pickle=False)
    info = json.loads(str(archive["info"]))
    count = len(tree.order)

    def read(name, channels, gray=None):
        arrays = {key.split(".")[1]: archive[key] for key in archive.files if key.startswith(name + ".")}
        values = _read_form(info["forms"][name], arrays, (count, channels), tree.level, gray)
        return values, inverse(tree, values.astype(np.float64) * info["step"]).astype(np.float32)

    color, gray = np.empty((count, sh_count, 3)), None
    for name, k, c in _sub_attributes(sh_count):
        shape = color[:, k, c].shape
        values, block = read(name, shape[1] * shape[2], gray if name.startswith("chroma") else None)
        if name.startswith("gray"):
            gray = values[:, 0].copy()
        color[:, k, c] = block.reshape(shape)
    return (color @ TO_RGB.T).astype(np.float32), read("sigma", 1)[1]

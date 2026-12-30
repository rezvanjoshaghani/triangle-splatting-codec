"""Geometry: a uniform vertex grid, and a lossless coder for the integer vertices.

The three vertices of a triangle are sorted along one axis. The first vertex is the anchor, and the other two are stored
as offsets from it. The triangles are sorted by the Morton code of their anchors, so an anchor is stored as the gap to
the previous code. The gaps and the offsets are coded with static rANS in the context of the previous triangle.
"""

import json
import struct

import numpy as np

from . import rans

MAGIC = b"GSG1"
MODELED_BITS = 12  # the lower bits of a wider offset column are stored as they are
MAX_GRID_BITS = 21  # three coordinates fit into a 64-bit Morton code

_SPREAD = ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249))
_COMPACT = ((2, 0x10C30C30C30C30C3), (4, 0x100F00F00F00F00F), (8, 0x1F0000FF0000FF), (16, 0x1F00000000FFFF), (32, 0x1FFFFF))


def morton_encode(points):
    """Interleave the bits of ``[N, 3]`` integers. The first coordinate has the lowest position."""
    codes = np.zeros(len(points), dtype=np.uint64)
    for axis in range(3):
        x = points[:, axis].astype(np.uint64)
        for shift, mask in _SPREAD:
            x = (x | (x << np.uint64(shift))) & np.uint64(mask)
        codes |= x << np.uint64(axis)
    return codes


def morton_decode(codes):
    points = np.empty((len(codes), 3), dtype=np.int64)
    for axis in range(3):
        x = (codes >> np.uint64(axis)) & np.uint64(0x1249249249249249)
        for shift, mask in _COMPACT:
            x = (x ^ (x >> np.uint64(shift))) & np.uint64(mask)
        points[:, axis] = x
    return points


def quantize(vertices, bits):
    """Round the vertices to ``2^bits`` levels per axis of their bounding box: the integers, the minimum and the steps."""
    if not 1 <= bits <= MAX_GRID_BITS:
        raise ValueError(f"the grid has between 1 and {MAX_GRID_BITS} bits per axis, not {bits}")
    flat = vertices.reshape(-1, 3).astype(np.float64)
    if not np.isfinite(flat).all():
        raise ValueError("a vertex is not finite")
    low, levels = flat.min(axis=0), (1 << bits) - 1
    span = flat.max(axis=0) - low
    step = np.where(span > 0, span / levels, 1.0)
    grid = np.clip(np.rint((flat - low) / step), 0, levels).astype(np.int64)
    return grid.reshape(-1, 3, 3), low, step


def dequantize(grid, low, step):
    return (np.asarray(low) + grid * np.asarray(step)).astype(np.float32)


def sort_vertices(grid, axis):
    """Sort the vertices of each triangle along ``axis``. Ties are broken by the other axes in the order x, y, z."""
    first, second, third = [axis] + [k for k in range(3) if k != axis]
    key = (grid[:, :, first] << 42) | (grid[:, :, second] << 21) | grid[:, :, third]
    return np.take_along_axis(grid, np.argsort(key, axis=1, kind="stable")[:, :, None], axis=1)


def _zigzag(values):
    return (values << 1) ^ (values >> 63)


def _unzigzag(values):
    return (values >> 1) ^ -(values & 1)


def canonical_order(grid):
    """Sort the triangles by the Morton code of the first vertex, then by the two zigzag-coded offsets."""
    offsets = _zigzag(grid[:, 1:] - grid[:, :1]).reshape(-1, 6)
    return np.lexsort((*offsets.T[::-1], morton_encode(grid[:, 0])))


def _encode_anchors(anchors):
    gaps = np.diff(morton_encode(anchors).astype(np.int64), prepend=0)
    classes = rans.bit_length(gaps)
    alphabet = int(classes.max(initial=0)) + 1
    table, coded = rans.encode(classes, rans.previous(classes), alphabet, alphabet)
    # The leading one of a gap is implied by its class. The bit after it is modeled, and the others are stored raw.
    high = classes >= 2
    top_table, top_coded = rans.encode((gaps[high] >> (classes[high] - 2)) & 1, classes[high], alphabet, 2)
    widths = np.maximum(classes - 2, 0)
    raw = rans.pack_bits(gaps & ((np.int64(1) << widths) - 1), widths)
    info = {"alphabet": alphabet, "table": len(table), "rans": len(coded), "top_table": len(top_table), "top_rans": len(top_coded), "raw": len(raw)}
    return table + coded + top_table + top_coded + raw, info


def _decode_anchors(blob, info, count):
    take, alphabet = _reader(blob), info["alphabet"]
    classes = rans.decode(take(info["table"]), take(info["rans"]), count, alphabet, alphabet, next_context=np.arange(alphabet))
    high = classes >= 2
    top = rans.decode(take(info["top_table"]), take(info["top_rans"]), int(high.sum()), alphabet, 2, contexts=classes[high])
    gaps = rans.unpack_bits(take(info["raw"]), np.maximum(classes - 2, 0))
    gaps[high] |= (2 + top) << (classes[high] - 2)
    gaps[classes == 1] = 1
    return morton_decode(np.cumsum(gaps).astype(np.uint64))


def _encode_column(column):
    width = int(column.max(initial=0)).bit_length()
    shift = max(0, width - MODELED_BITS)
    symbols, alphabet = column >> shift, 1 << (width - shift)
    contexts = width - shift + 1
    table, coded = rans.encode(symbols, rans.previous(rans.bit_length(symbols)), contexts, alphabet)
    raw = rans.pack_bits(column & ((1 << shift) - 1), np.full(len(column), shift)) if shift else b""
    return table + coded + raw, {"width": width, "shift": shift, "contexts": contexts, "table": len(table), "rans": len(coded), "raw": len(raw)}


def _decode_column(take, info, count):
    alphabet, shift = 1 << (info["width"] - info["shift"]), info["shift"]
    next_context = rans.bit_length(np.arange(alphabet))
    column = rans.decode(take(info["table"]), take(info["rans"]), count, info["contexts"], alphabet, next_context=next_context)
    raw = take(info["raw"])
    return (column << shift) | rans.unpack_bits(raw, np.full(count, shift)) if shift else column


def _reader(blob):
    offset = 0

    def take(length):
        nonlocal offset
        offset += length
        return blob[offset - length : offset]

    return take


def _encode_on_axis(grid, bits, axis):
    offsets = grid[:, 1:] - grid[:, :1]
    columns = _zigzag(offsets)
    # On the sort axis, no offset is negative, and the second one is at least as large as the first one.
    columns[:, 0, axis] = offsets[:, 0, axis]
    columns[:, 1, axis] = offsets[:, 1, axis] - offsets[:, 0, axis]
    anchors, anchor_info = _encode_anchors(grid[:, 0])
    coded = [_encode_column(column) for column in columns.reshape(-1, 6).T]
    offset_blob = b"".join(blob for blob, _ in coded)
    # "arm" and "anchor_context" are constant. They are kept so that the segment equals the one in the files of the paper.
    meta = {"n": len(grid), "bits": bits, "arm": "gaps_neighbour", "anchor_context": "previous_top_bit", "vertex_sort_axis": axis,
            "anchor": anchor_info, "anchor_bytes": len(anchors), "offsets": [info for _, info in coded], "offsets_bytes": len(offset_blob)}
    header = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    return MAGIC + struct.pack("<I", len(header)) + header + anchors + offset_blob


def encode(grid, bits):
    """Code the integer vertices on the best of the three sort axes.

    Returns the segment, the vertices as the decoder will have them, and the order that was applied to the triangles.
    """
    best = None
    for axis in range(3):
        vertices = sort_vertices(grid, axis)
        order = canonical_order(vertices)
        vertices = vertices[order]
        segment = _encode_on_axis(vertices, bits, axis)
        if best is None or len(segment) < len(best[0]):
            best = segment, vertices, order
    return best


def decode(segment):
    """The integer vertices ``[N, 3, 3]`` in canonical order."""
    if segment[:4] != MAGIC:
        raise ValueError("this is not a geometry segment")
    take = _reader(segment[8:])
    meta = json.loads(take(struct.unpack_from("<I", segment, 4)[0]))
    count, axis = meta["n"], meta["vertex_sort_axis"]
    anchors = _decode_anchors(take(meta["anchor_bytes"]), meta["anchor"], count)
    columns = np.stack([_decode_column(take, info, count) for info in meta["offsets"]], axis=1).reshape(-1, 2, 3)
    offsets = _unzigzag(columns)
    offsets[:, 0, axis] = columns[:, 0, axis]
    offsets[:, 1, axis] = columns[:, 0, axis] + columns[:, 1, axis]
    return np.concatenate([anchors[:, None], anchors[:, None] + offsets], axis=1)

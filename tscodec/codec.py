"""The compressed file: a header, then the geometry, the appearance, and the opacity.

    8 bytes   identification
    2 x u32   version, length of the header
    header    JSON
    3 x       u64 length, segment

All integers are little-endian.
"""

import json
import struct
import zlib

import numpy as np
import zstandard

from . import appearance, geometry
from .model import TriangleModel
from .octree import build_octree

MAGIC = b"TSCODEC\0"
VERSION = 1
SEGMENTS = ("geometry", "appearance", "opacity")
OPACITY_LEVELS = 255


def _encode_opacity(logits):
    if np.isnan(logits).any() or not np.isfinite(logits).any():
        raise ValueError("the opacity has NaN or no finite value")
    logits = logits.astype(np.float64)
    finite = logits[np.isfinite(logits)]  # a fully opaque triangle can have an infinite logit
    low, high = float(finite.min()), float(finite.max())
    codes = np.zeros(logits.shape, dtype=np.uint8)
    if high > low:
        codes = np.rint((np.clip(logits, low, high) - low) * (OPACITY_LEVELS / (high - low))).astype(np.uint8)
    return zstandard.ZstdCompressor(level=19).compress(codes.tobytes()), [low, high]


def _decode_opacity(segment, limits, count):
    codes = np.frombuffer(zstandard.ZstdDecompressor().decompress(segment), dtype=np.uint8).reshape(count, 1)
    low, high = limits
    return (low + codes.astype(np.float64) * ((high - low) / OPACITY_LEVELS)).astype(np.float32)


def encode(model, step=0.15, bits=16):
    """Compress a trained model.

    ``step`` is the quantization step of the appearance. A larger step gives a smaller file with a lower quality.
    ``bits`` is the precision of the vertices per axis. The results in the paper use 16 bits.
    """
    if len(model) == 0 or step <= 0:
        raise ValueError("the model is empty or the step is not positive")
    grid, low, grid_step = geometry.quantize(model.triangles_points, bits)
    geometry_segment, grid, order = geometry.encode(grid, bits)
    model = model.reorder(order)
    appearance_segment = appearance.encode(model, build_octree(grid, bits), step)
    opacity_segment, limits = _encode_opacity(model.opacity)

    segments = (geometry_segment, appearance_segment, opacity_segment)
    header = {
        "triangles": len(model),
        "active_sh_degree": model.active_sh_degree,
        "sh_coefficients": 1 + model.features_rest.shape[1],
        "vertex_bits": bits,
        "vertex_min": low.tolist(),
        "vertex_step": grid_step.tolist(),
        "opacity_range": limits,
        "appearance_step": step,
        "bytes": dict(zip(SEGMENTS, map(len, segments))),
        "crc32": dict(zip(SEGMENTS, map(zlib.crc32, segments))),
    }
    header = json.dumps(header).encode()
    parts = [MAGIC, struct.pack("<II", VERSION, len(header)), header]
    for segment in segments:
        parts += [struct.pack("<Q", len(segment)), segment]
    return b"".join(parts)


def _read(data):
    if data[:8] != MAGIC:
        raise ValueError("this is not a compressed Triangle Splatting model")
    version, length = struct.unpack_from("<II", data, 8)
    if version != VERSION:
        raise ValueError(f"unknown version {version}")
    header, offset, segments = json.loads(data[16 : 16 + length]), 16 + length, []
    for name in SEGMENTS:
        (length,) = struct.unpack_from("<Q", data, offset)
        segments.append(data[offset + 8 : offset + 8 + length])
        offset += 8 + length
        if zlib.crc32(segments[-1]) != header["crc32"][name]:
            raise ValueError(f"the {name} segment is damaged")
    return header, segments


def read_header(data):
    return _read(data)[0]


def decode(data):
    """Decompress a file to a model whose triangles are in canonical order."""
    header, (geometry_segment, appearance_segment, opacity_segment) = _read(data)
    grid = geometry.decode(geometry_segment)
    tree = build_octree(grid, header["vertex_bits"])
    color, sigma = appearance.decode(appearance_segment, tree, header["sh_coefficients"])
    return TriangleModel(
        triangles_points=geometry.dequantize(grid, header["vertex_min"], header["vertex_step"]),
        sigma=sigma,
        opacity=_decode_opacity(opacity_segment, header["opacity_range"], len(grid)),
        features_dc=color[:, :1],
        features_rest=color[:, 1:],
        active_sh_degree=header["active_sh_degree"],
    )

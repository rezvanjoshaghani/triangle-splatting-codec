"""The region-adaptive hierarchical transform (RAHT) on an octree of the decoded triangles.

Each triangle is a leaf at its integer centroid. The encoder and the decoder build the same tree from the decoded
geometry, so nothing about the tree is stored. The transform follows de Queiroz and Chou, IEEE Transactions on Image
Processing 25(8), 2016. It is orthonormal, so the squared error of the coefficients is that of the attributes.
"""

from dataclasses import dataclass

import numpy as np

from .geometry import morton_encode

CHANNELS_AT_ONCE = 16  # limits the memory of a transform


@dataclass(frozen=True)
class Octree:
    order: np.ndarray  # the triangle of each leaf, in the order of the keys
    merges: list  # from fine to coarse: (left nodes, right nodes, left weights, right weights)
    level: np.ndarray  # merge level of each coefficient: 0 for the root, then from coarse to fine


def build_octree(grid, bits):
    """``grid`` holds the integer vertices ``[N, 3, 3]`` in canonical order."""
    count = len(grid)
    codes = morton_encode((grid.sum(axis=1) + 1) // 3)
    order = np.argsort(codes, kind="stable")
    codes = codes[order]
    # Triangles in one voxel are numbered, and the number is appended to the code as the lowest bits of the key.
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    occupancy = np.diff(np.r_[starts, count])
    number = np.arange(count) - np.repeat(starts, occupancy)
    number_bits = int(occupancy.max() - 1).bit_length()
    if 3 * bits + number_bits > 64:
        raise ValueError(f"a voxel holds {occupancy.max()} triangles, and the keys need more than 64 bits")
    keys = (codes << np.uint64(number_bits)) | number.astype(np.uint64)

    # Remove one bit of the keys at a time and merge the nodes that become equal. A node is named by its first leaf.
    size, nodes, merges = np.ones(count), np.arange(count), []
    for _ in range(3 * bits + number_bits):
        keys = keys >> np.uint64(1)
        pairs = np.flatnonzero(keys[1:] == keys[:-1])
        if len(pairs) == 0:
            continue
        left, right = nodes[pairs], nodes[pairs + 1]
        total = size[left] + size[right]
        merges.append((left, right, np.sqrt(size[left] / total)[:, None], np.sqrt(size[right] / total)[:, None]))
        size[left] = total
        keep = np.ones(len(nodes), dtype=bool)
        keep[pairs + 1] = False
        nodes, keys = nodes[keep], keys[keep]
    level = np.repeat(np.arange(len(merges) + 1), [1] + [len(left) for left, *_ in reversed(merges)])
    return Octree(order, merges, level)


def forward(tree, values):
    """``[N, C]`` values per triangle to ``[N, C]`` coefficients: the root, then the merges from coarse to fine."""
    out = np.empty(values.shape, dtype=np.float64)
    for start in range(0, values.shape[1], CHANNELS_AT_ONCE):
        channels = slice(start, start + CHANNELS_AT_ONCE)
        low, end = values[tree.order, channels].astype(np.float64), len(values)
        for left, right, a, b in tree.merges:
            x, y = low[left], low[right]
            low[left] = a * x + b * y
            out[end - len(left) : end, channels] = b * -x + a * y
            end -= len(left)
        out[0, channels] = low[0]
    return out


def inverse(tree, coefficients):
    out = np.empty(coefficients.shape, dtype=np.float64)
    for start in range(0, coefficients.shape[1], CHANNELS_AT_ONCE):
        channels = slice(start, start + CHANNELS_AT_ONCE)
        low, end = np.empty_like(out[:, channels]), 1
        low[0] = coefficients[0, channels]
        for left, right, a, b in reversed(tree.merges):
            high = coefficients[end : end + len(left), channels]
            end += len(left)
            x = low[left]
            low[left] = a * x - b * high
            low[right] = b * x + a * high
        out[tree.order, channels] = low
    return out

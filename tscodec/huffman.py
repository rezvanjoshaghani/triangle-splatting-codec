"""Block Huffman code for quantized coefficients, similar to the entropy coder of JPEG.

Each channel is split into blocks of 16 rows. A nonzero coefficient is one symbol, which joins the number of zeros
before it and its bit length, followed by the bits of the value. Another symbol ends a block that ends with zeros.
"""

import heapq

import numpy as np
from numba import njit

BLOCK = 16
_KEYS = (BLOCK + 1) * 64  # key = (zeros + 1) * 64 + bit length, and 0 for the end of a block


@njit(cache=True)
def _bits(magnitude):
    length = 0
    while magnitude:
        magnitude >>= 1
        length += 1
    return length


@njit(cache=True)
def _count(values, counts, first):
    """Count the symbols and note when each one appears first."""
    seen = 0
    for start in range(0, values.shape[0], BLOCK):
        for c in range(values.shape[1]):
            zeros = 0
            for i in range(start, start + BLOCK):
                value = values[i, c] if i < values.shape[0] else 0
                if value == 0:
                    zeros += 1
                    if i < start + BLOCK - 1:
                        continue
                    key = 0
                else:
                    key = (zeros + 1) * 64 + _bits(abs(value))
                    zeros = 0
                if counts[key] == 0:
                    first[key] = seen
                counts[key] += 1
                seen += 1


@njit(cache=True)
def _write(values, codes, lengths, out):
    state = np.zeros(3, dtype=np.int64)  # bits that wait, their number, and the position in the output

    def put(code, length):
        state[0], state[1] = (state[0] << length) | code, state[1] + length
        while state[1] >= 8:
            state[1] -= 8
            out[state[2]] = state[0] >> state[1]
            state[0] &= (1 << state[1]) - 1
            state[2] += 1

    for start in range(0, values.shape[0], BLOCK):
        for c in range(values.shape[1]):
            zeros = 0
            for i in range(start, start + BLOCK):
                value = np.int64(values[i, c]) if i < values.shape[0] else 0
                if value == 0:
                    zeros += 1
                    if i == start + BLOCK - 1:
                        put(codes[0], lengths[0])
                    continue
                bits = _bits(abs(value))
                key = (zeros + 1) * 64 + bits
                put(codes[key], lengths[key])
                put(value if value > 0 else value + (1 << bits) - 1, bits)
                zeros = 0
    if state[1]:
        out[state[2]] = state[0] << (8 - state[1])


@njit(cache=True)
def _read(stream, keys, first_code, first_index, per_length, values):
    position = 0
    for start in range(0, values.shape[0], BLOCK):
        for c in range(values.shape[1]):
            i = start
            while i < start + BLOCK:
                code, length = 0, 0
                while True:
                    code = (code << 1) | ((stream[position >> 3] >> (7 - (position & 7))) & 1)
                    position += 1
                    length += 1
                    if 0 <= code - first_code[length] < per_length[length]:
                        break
                key = keys[first_index[length] + code - first_code[length]]
                if key == 0:
                    break
                i += key // 64 - 1
                bits, value = key % 64, 0
                for _ in range(bits):
                    value = (value << 1) | ((stream[position >> 3] >> (7 - (position & 7))) & 1)
                    position += 1
                values[i, c] = value if value >> (bits - 1) else value - (1 << bits) + 1
                i += 1


def _code_lengths(counts, first):
    """Huffman code lengths. Equal counts are merged in the order in which the symbols appear."""
    keys = np.flatnonzero(counts)
    keys = keys[np.argsort(first[keys])]
    lengths = np.zeros(len(counts), dtype=np.int64)
    heap = [(int(counts[key]), i, [int(key)]) for i, key in enumerate(keys)]
    if len(heap) == 1:
        lengths[keys] = 1
    heapq.heapify(heap)
    for i in range(len(keys), 2 * len(keys) - 1):
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        lengths[a[2] + b[2]] += 1
        heapq.heappush(heap, (a[0] + b[0], i, a[2] + b[2]))
    return lengths


def _canonical_code(keys, key_lengths):
    """First code, first index and number of symbols for each code length. The symbols are sorted by length and key."""
    per_length = np.bincount(key_lengths, minlength=int(key_lengths.max()) + 1).astype(np.int64)
    first_index = np.cumsum(per_length) - per_length
    first_code = np.zeros_like(per_length)
    for length in range(1, len(per_length)):
        first_code[length] = (first_code[length - 1] + per_length[length - 1]) << 1
    return first_code, first_index, per_length


def encode(values):
    """Code ``[N, C]`` int32 coefficients. Returns the bits, the symbols and their code lengths."""
    counts, first = np.zeros(_KEYS, dtype=np.int64), np.zeros(_KEYS, dtype=np.int64)
    _count(values, counts, first)
    lengths = _code_lengths(counts, first)
    keys = np.flatnonzero(lengths)
    keys = keys[np.argsort(lengths[keys], kind="stable")]
    first_code, first_index, _ = _canonical_code(keys, lengths[keys])
    codes = np.zeros(_KEYS, dtype=np.int64)
    codes[keys] = first_code[lengths[keys]] + np.arange(len(keys)) - first_index[lengths[keys]]
    total = int((counts * (lengths + np.arange(_KEYS) % 64)).sum())
    out = np.zeros((total + 7) // 8, dtype=np.uint8)
    _write(values, codes, lengths, out)
    return out, keys.astype(np.uint16), lengths[keys].astype(np.uint8)


def decode(stream, keys, lengths, shape):
    rows = -(-shape[0] // BLOCK) * BLOCK
    values = np.zeros((rows, shape[1]), dtype=np.int32)
    _read(stream, keys.astype(np.int64), *_canonical_code(keys, lengths.astype(np.int64)), values)
    return values[: shape[0]]

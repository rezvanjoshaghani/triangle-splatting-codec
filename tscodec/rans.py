"""Static rANS with one frequency table per context, and plain bit packing."""

import struct

import numpy as np
import zstandard
from numba import njit

PROB_BITS = 15  # the frequencies of a table sum to 2^15
STATE_MIN = 1 << 23  # lower bound of the 32-bit state, which is renormalized by single bytes
ZSTD_LEVEL = 19


def bit_length(values):
    """Number of bits of each non-negative integer: 0 for 0, and floor(log2 v) + 1 for v > 0."""
    values = np.asarray(values, dtype=np.int64)
    high = values >> 32  # each half is exact as a float
    length = np.where(high > 0, 32 + np.frexp(high.astype(np.float64))[1], np.frexp((values & 0xFFFFFFFF).astype(np.float64))[1])
    return length.astype(np.int64)


def previous(values):
    """The value before each value, and 0 for the first one."""
    return np.concatenate([np.zeros(min(len(values), 1), dtype=np.int64), values[:-1]])


def _normalize(counts):
    """Scale the counts to a sum of 2^15, where every symbol that occurs keeps at least 1."""
    total = 1 << PROB_BITS
    present = counts > 0
    table = np.where(present, np.maximum(1, counts * total // counts.sum()), 0)
    order = np.argsort(-counts, kind="stable")[: int(present.sum())]
    excess = int(table.sum()) - total
    if excess < 0:
        table[order[0]] -= excess
    i = 0
    while excess > 0:
        take = min(excess, int(table[order[i % len(order)]]) - 1)
        table[order[i % len(order)]] -= take
        excess -= take
        i += 1
    return table


def _tables(symbols, contexts, context_count, alphabet):
    counts = np.bincount(contexts * alphabet + symbols, minlength=context_count * alphabet)
    tables = np.zeros((context_count, alphabet), dtype=np.int64)
    for row, count in zip(tables, counts.reshape(context_count, alphabet)):
        if count.any():
            row[:] = _normalize(count)
        else:
            row[0] = 1 << PROB_BITS  # a context that does not occur
    return tables


def _pack_tables(tables):
    parts = []
    for row in tables:
        present = np.flatnonzero(row)
        parts += [struct.pack("<I", len(present)), present.astype("<u2").tobytes(), (row[present] - 1).astype("<u2").tobytes()]
    return zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(b"".join(parts))


def _unpack_tables(blob, context_count, alphabet):
    blob = zstandard.ZstdDecompressor().decompress(blob)
    tables, offset = np.zeros((context_count, alphabet), dtype=np.int64), 0
    for row in tables:
        (present,) = struct.unpack_from("<I", blob, offset)
        symbols, values = np.frombuffer(blob, dtype="<u2", count=2 * present, offset=offset + 4).reshape(2, present)
        row[symbols] = values.astype(np.int64) + 1
        offset += 4 + 4 * present
    return tables


def _cumulative(tables):
    return np.cumsum(tables, axis=1) - tables


@njit(cache=True)
def _encode(symbols, contexts, tables, starts):
    out = np.empty(4 * len(symbols) + 16, dtype=np.uint8)
    position, state = len(out), STATE_MIN
    for i in range(len(symbols) - 1, -1, -1):
        frequency, start = tables[contexts[i], symbols[i]], starts[contexts[i], symbols[i]]
        while state >= ((STATE_MIN >> PROB_BITS) << 8) * frequency:
            position -= 1
            out[position] = state & 0xFF
            state >>= 8
        state = ((state // frequency) << PROB_BITS) + state % frequency + start
    for shift in (0, 8, 16, 24):
        position -= 1
        out[position] = (state >> shift) & 0xFF
    return out[position:].copy()


@njit(cache=True)
def _decode(stream, contexts, next_context, tables, starts, lookup, count):
    """``contexts`` gives the context of every symbol. If it is empty, the previous symbol ``s`` gives ``next_context[s]``."""
    out = np.empty(count, dtype=np.int64)
    state, position, context = 0, 4, 0
    for i in range(4):
        state = (state << 8) | int(stream[i])
    for i in range(count):
        if len(contexts):
            context = contexts[i]
        slot = state & ((1 << PROB_BITS) - 1)
        symbol = lookup[context, slot]
        state = tables[context, symbol] * (state >> PROB_BITS) + slot - starts[context, symbol]
        while state < STATE_MIN:
            state = (state << 8) | int(stream[position])
            position += 1
        out[i] = symbol
        if not len(contexts):
            context = next_context[symbol]
    return out


def encode(symbols, contexts, context_count, alphabet):
    """Return the compressed tables and the coded symbols."""
    tables = _tables(symbols, contexts, context_count, alphabet)
    coded = _encode(symbols, contexts, tables, _cumulative(tables)).tobytes() if len(symbols) else b""
    return _pack_tables(tables), coded


def decode(table_blob, coded, count, context_count, alphabet, contexts=None, next_context=None):
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    tables = _unpack_tables(table_blob, context_count, alphabet)
    lookup = np.stack([np.repeat(np.arange(alphabet, dtype=np.int16), row) for row in tables])
    empty = np.zeros(0, dtype=np.int64)
    contexts = empty if contexts is None else contexts
    next_context = empty if next_context is None else next_context
    return _decode(np.frombuffer(coded, dtype=np.uint8), contexts, next_context, tables, _cumulative(tables), lookup, count)


@njit(cache=True)
def _pack_bits(values, widths, total):
    out, bit = np.zeros((total + 7) // 8, dtype=np.uint8), 0
    for value, width in zip(values, widths):
        for i in range(width):
            out[bit >> 3] |= np.uint8(((value >> i) & 1) << (bit & 7))
            bit += 1
    return out


@njit(cache=True)
def _unpack_bits(packed, widths):
    out, bit = np.zeros(len(widths), dtype=np.int64), 0
    for i in range(len(widths)):
        for k in range(widths[i]):
            out[i] |= np.int64((packed[bit >> 3] >> (bit & 7)) & 1) << k
            bit += 1
    return out


def pack_bits(values, widths):
    """Store the lowest ``widths[i]`` bits of each value without a model."""
    return _pack_bits(values, widths, int(widths.sum())).tobytes()


def unpack_bits(blob, widths):
    return _unpack_bits(np.frombuffer(blob, dtype=np.uint8), widths)

"""Context-adaptive binary arithmetic coder for the quantized coefficients of one sub-attribute.

A coefficient is written as a zero flag, a sign, and its magnitude minus one: a unary code of up to 12 bits, then an
Exp-Golomb code for the rest. The context of the zero flag and of the unary bits is the merge level, the magnitude of
the same channel at the previous node of this level and, for chroma, the magnitude of the gray coefficient of the same
node. The coder is a range coder with a 32-bit range and carry propagation, as in LZMA.
"""

import numpy as np
from numba import njit

PROB_BITS = 15
PROB_ONE = 1 << PROB_BITS
PROB_HALF = PROB_ONE // 2
PROB_MIN = 64
FAST, SLOW = 4, 7  # a probability is the mean of two estimates that move by 1/16 and 1/128 of the error
RANGE_MIN = 1 << 24
UNARY_BITS = 12
CLASSES = 4  # magnitudes 0, 1, 2, and at least 3


@njit(cache=True)
def _probability(model, i):
    """Probability of a zero bit under the context ``i``."""
    one = (model[i, 0] + model[i, 1]) >> 1
    return PROB_ONE - min(max(one, PROB_MIN), PROB_ONE - PROB_MIN)


@njit(cache=True)
def _adapt(model, i, bit):
    model[i, 0] += ((bit << PROB_BITS) - model[i, 0]) >> FAST
    model[i, 1] += ((bit << PROB_BITS) - model[i, 1]) >> SLOW


@njit(cache=True)
def _context(values, gray, level, i, c):
    previous = min(abs(values[i - 1, c]), CLASSES - 1) if i > 0 and level[i - 1] == level[i] else 0
    return (level[i] * CLASSES + previous) * CLASSES + min(abs(gray[i]), CLASSES - 1)


# Encoder state: low end of the range, range, last byte that is not written yet, number of bytes that wait for a carry,
# and position in the output.


@njit(cache=True)
def _shift(state, out):
    low, byte, position = state[0], state[2], state[4]
    if low < 0xFF000000 or low >= 1 << 32:
        carry = low >> 32
        for _ in range(state[3]):
            out[position] = (byte + carry) & 0xFF
            position += 1
            byte = 0xFF
        state[2], state[3], state[4] = (low >> 24) & 0xFF, 0, position
    state[3] += 1
    state[0] = (low & 0xFFFFFF) << 8


@njit(cache=True)
def _put(state, out, bit, zero):
    bound = (state[1] >> PROB_BITS) * zero
    if bit:
        state[0] += bound
        state[1] -= bound
    else:
        state[1] = bound
    while state[1] < RANGE_MIN:
        state[1] <<= 8
        _shift(state, out)


@njit(cache=True)
def _encode(values, level, gray, contexts, out):
    zero = np.full((contexts, 2), PROB_HALF, dtype=np.int64)
    sign = np.full((1, 2), PROB_HALF, dtype=np.int64)
    unary = np.full((contexts * UNARY_BITS, 2), PROB_HALF, dtype=np.int64)
    state = np.array([0, 0xFFFFFFFF, 0, 1, 0], dtype=np.int64)
    for i in range(values.shape[0]):
        for c in range(values.shape[1]):
            value = values[i, c]
            context = _context(values, gray, level, i, c)
            bit = int(value != 0)
            _put(state, out, bit, _probability(zero, context))
            _adapt(zero, context, bit)
            if not bit:
                continue
            bit = int(value < 0)
            _put(state, out, bit, _probability(sign, 0))
            _adapt(sign, 0, bit)
            rest = abs(value) - 1
            for k in range(UNARY_BITS):
                bit = int(rest > k)
                _put(state, out, bit, _probability(unary, context * UNARY_BITS + k))
                _adapt(unary, context * UNARY_BITS + k, bit)
                if not bit:
                    break
            if rest >= UNARY_BITS:
                rest += 1 - UNARY_BITS
                length = 0
                while rest >> (length + 1):
                    length += 1
                    _put(state, out, 1, PROB_HALF)
                _put(state, out, 0, PROB_HALF)
                for k in range(length - 1, -1, -1):
                    _put(state, out, (rest >> k) & 1, PROB_HALF)
    for _ in range(5):
        _shift(state, out)
    return state[4]


# Decoder state: offset of the code in the range, range, and position in the input.


@njit(cache=True)
def _get(state, stream, zero):
    bound = (state[1] >> PROB_BITS) * zero
    bit = int(state[0] >= bound)
    if bit:
        state[0] -= bound
        state[1] -= bound
    else:
        state[1] = bound
    while state[1] < RANGE_MIN:
        state[1] <<= 8
        state[0] = (state[0] << 8) | int(stream[state[2]])
        state[2] += 1
    return bit


@njit(cache=True)
def _decode(stream, level, gray, contexts, values):
    zero = np.full((contexts, 2), PROB_HALF, dtype=np.int64)
    sign = np.full((1, 2), PROB_HALF, dtype=np.int64)
    unary = np.full((contexts * UNARY_BITS, 2), PROB_HALF, dtype=np.int64)
    state = np.array([0, 0xFFFFFFFF, 5], dtype=np.int64)
    for i in range(5):
        state[0] = ((state[0] << 8) | int(stream[i])) & 0xFFFFFFFF
    for i in range(values.shape[0]):
        for c in range(values.shape[1]):
            context = _context(values, gray, level, i, c)
            bit = _get(state, stream, _probability(zero, context))
            _adapt(zero, context, bit)
            if not bit:
                continue
            negative = _get(state, stream, _probability(sign, 0))
            _adapt(sign, 0, negative)
            rest = 0
            while rest < UNARY_BITS:
                bit = _get(state, stream, _probability(unary, context * UNARY_BITS + rest))
                _adapt(unary, context * UNARY_BITS + rest, bit)
                if not bit:
                    break
                rest += 1
            if rest == UNARY_BITS:
                length, tail = 0, 1
                while _get(state, stream, PROB_HALF):
                    length += 1
                for _ in range(length):
                    tail = (tail << 1) | _get(state, stream, PROB_HALF)
                rest += tail - 1
            values[i, c] = -(rest + 1) if negative else rest + 1


def _contexts(level):
    return (int(level.max()) + 1) * CLASSES * CLASSES


def encode(values, level, gray=None):
    """Code ``[N, C]`` int32 coefficients whose rows are at the merge levels ``level``."""
    gray = np.zeros(len(values), dtype=np.int32) if gray is None else gray
    # A modeled bit costs at most 9 bits. A value has a zero flag and, if it is not zero, at most 13 more modeled bits
    # and 63 others, which is less than 24 bytes.
    out = np.empty(values.size * 5 // 4 + 24 * np.count_nonzero(values) + 64, dtype=np.uint8)
    return out[: _encode(values, level, gray, _contexts(level), out)].tobytes()


def decode(blob, shape, level, gray=None):
    gray = np.zeros(shape[0], dtype=np.int32) if gray is None else gray
    values = np.zeros(shape, dtype=np.int32)
    stream = np.frombuffer(blob + bytes(16), dtype=np.uint8)  # the decoder reads a few bytes ahead
    _decode(stream, level, gray, _contexts(level), values)
    return values

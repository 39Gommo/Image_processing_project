"""
A basic 32-bit integer arithmetic (range) coder over the byte alphabet
0-255, using cumulative frequencies built from the image itself.
"""
import numpy as np

TOP = 1 << 32
HALF = 1 << 31
QUARTER = 1 << 30


def _build_cum_freq(gray_array):
    flat = gray_array.flatten()
    freq = np.ones(257, dtype=np.int64)  # +1 smoothing, index 256 = EOF symbol
    for v in flat:
        freq[int(v)] += 1
    cum = np.zeros(258, dtype=np.int64)
    for i in range(257):
        cum[i + 1] = cum[i] + freq[i]
    return freq, cum  # cum[-1] = total


def arithmetic_encode(gray_array):
    flat = gray_array.flatten()
    freq, cum = _build_cum_freq(gray_array)
    total = int(cum[-1])

    low, high = 0, TOP - 1
    pending_bits = 0
    output = []

    def emit(bit):
        output.append(bit)
        nonlocal pending_bits
        while pending_bits > 0:
            output.append(1 - bit)
            pending_bits -= 1

    symbols = list(flat) + [256]  # append EOF symbol
    for sym in symbols:
        span = high - low + 1
        high = low + span * int(cum[sym + 1]) // total - 1
        low = low + span * int(cum[sym]) // total

        while True:
            if high < HALF:
                emit(0)
            elif low >= HALF:
                emit(1)
                low -= HALF
                high -= HALF
            elif low >= QUARTER and high < HALF + QUARTER:
                pending_bits += 1
                low -= QUARTER
                high -= QUARTER
            else:
                break
            low <<= 1
            high = (high << 1) | 1

    pending_bits += 1
    emit(0 if low < QUARTER else 1)

    bitstring = "".join(str(b) for b in output)
    info = {"total_symbols": len(symbols), "alphabet_size": int(np.sum(freq > 1))}
    payload = {"bitstring": bitstring, "freq": freq.tolist()}
    return payload, len(bitstring), info


def arithmetic_decode(payload, shape):
    bitstring = payload["bitstring"]
    freq = np.array(payload["freq"], dtype=np.int64)
    cum = np.zeros(258, dtype=np.int64)
    for i in range(257):
        cum[i + 1] = cum[i] + freq[i]
    total = int(cum[-1])

    def bit_at(i):
        return int(bitstring[i]) if i < len(bitstring) else 0

    pos = 0
    code = 0
    for _ in range(32):
        code = (code << 1) | bit_at(pos)
        pos += 1

    low, high = 0, TOP - 1
    decoded = []

    n_pixels = int(np.prod(shape))
    while len(decoded) < n_pixels:
        span = high - low + 1
        value = ((code - low + 1) * total - 1) // span

        sym = int(np.searchsorted(cum, value, side="right") - 1)
        sym = min(sym, 256)
        if sym != 256:
            decoded.append(sym)

        high = low + span * int(cum[sym + 1]) // total - 1
        low = low + span * int(cum[sym]) // total

        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                low -= HALF
                high -= HALF
                code -= HALF
            elif low >= QUARTER and high < HALF + QUARTER:
                low -= QUARTER
                high -= QUARTER
                code -= QUARTER
            else:
                break
            low <<= 1
            high = (high << 1) | 1
            code = (code << 1) | bit_at(pos)
            pos += 1

        if sym == 256:
            break

    return np.array(decoded[:n_pixels], dtype=np.uint8).reshape(shape)

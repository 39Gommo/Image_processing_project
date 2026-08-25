"""Classic dictionary-based LZW coding over the image's byte stream."""
import numpy as np
import math


def lzw_encode(gray_array):
    data = gray_array.flatten().tobytes()

    dictionary = {bytes([i]): i for i in range(256)}
    next_code = 256
    w = b""
    codes = []

    for byte in data:
        c = bytes([byte])
        wc = w + c
        if wc in dictionary:
            w = wc
        else:
            codes.append(dictionary[w])
            dictionary[wc] = next_code
            next_code += 1
            w = c
    if w:
        codes.append(dictionary[w])

    # each code needs ceil(log2(next_code)) bits at time of emission; we use
    # a simple upper bound (bits needed for the final dictionary size) for
    # the size estimate, which is how a real LZW bitstream is packed.
    max_code = max(codes) if codes else 0
    bits_per_code = max(9, math.ceil(math.log2(max_code + 2)))
    compressed_bits = len(codes) * bits_per_code

    info = {"num_codes": len(codes), "bits_per_code": bits_per_code,
            "dictionary_size": next_code}
    payload = {"codes": codes}
    return payload, compressed_bits, info


def lzw_decode(payload, shape):
    codes = payload["codes"]
    dictionary = {i: bytes([i]) for i in range(256)}
    next_code = 256

    result = bytearray()
    w = dictionary[codes[0]]
    result += w
    for k in codes[1:]:
        if k in dictionary:
            entry = dictionary[k]
        elif k == next_code:
            entry = w + w[:1]
        else:
            raise ValueError("Bad LZW code stream")
        result += entry
        dictionary[next_code] = w + entry[:1]
        next_code += 1
        w = entry

    arr = np.frombuffer(bytes(result), dtype=np.uint8)
    return arr.reshape(shape)

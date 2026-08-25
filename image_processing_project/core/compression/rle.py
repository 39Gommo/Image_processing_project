"""Run-Length Encoding (RLE) for a grayscale image."""
import numpy as np


def rle_encode(gray_array):
    flat = gray_array.flatten()
    runs = []
    prev = flat[0]
    count = 1
    for val in flat[1:]:
        if val == prev and count < 255:
            count += 1
        else:
            runs.append((int(prev), count))
            prev, count = val, 1
    runs.append((int(prev), count))

    # each run stored as 1 byte value + 1 byte count -> 2 bytes/run
    compressed_bits = len(runs) * (8 + 8)
    info = {"num_runs": len(runs)}
    return runs, compressed_bits, info


def rle_decode(runs, shape):
    pixels = []
    for value, count in runs:
        pixels.extend([value] * count)
    return np.array(pixels, dtype=np.uint8).reshape(shape)

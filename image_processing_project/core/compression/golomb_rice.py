"""
Golomb-Rice coding, applied to the residuals between consecutive pixels
(so that the values being coded cluster near zero, which is exactly what
Rice coding is good at).
"""
import numpy as np


def _optimal_k(mean_abs_value):
    if mean_abs_value <= 0:
        return 0
    k = max(0, int(np.ceil(np.log2(mean_abs_value + 1))))
    return k


def _zigzag(n):
    """Map signed int to unsigned so negative residuals can be Rice-coded."""
    return (n << 1) if n >= 0 else (((-n) << 1) - 1)


def _unzigzag(u):
    return (u >> 1) if (u % 2 == 0) else -((u + 1) >> 1)


def golomb_rice_encode(gray_array):
    flat = gray_array.flatten().astype(np.int32)
    residuals = np.diff(flat, prepend=flat[0])
    mapped = [_zigzag(int(r)) for r in residuals]

    k = _optimal_k(np.mean(mapped) if len(mapped) else 0)
    m = 1 << k

    bits = []
    for u in mapped:
        q, r = divmod(u, m)
        bits.append("1" * q + "0")          # unary quotient
        if k > 0:
            bits.append(format(r, f"0{k}b"))  # k-bit remainder
    bitstring = "".join(bits)

    info = {"k_parameter": k, "num_residuals": len(mapped)}
    payload = {"bitstring": bitstring, "k": k, "first_value": int(flat[0])}
    return payload, len(bitstring), info


def golomb_rice_decode(payload, shape):
    bitstring = payload["bitstring"]
    k = payload["k"]
    m = 1 << k

    residuals = []
    i = 0
    n = len(bitstring)
    while i < n:
        q = 0
        while bitstring[i] == "1":
            q += 1
            i += 1
        i += 1  # skip the terminating 0
        r = 0
        if k > 0:
            r = int(bitstring[i:i + k], 2)
            i += k
        residuals.append(_unzigzag(q * m + r))

    pixels = np.zeros(len(residuals), dtype=np.int64)
    pixels[0] = payload["first_value"]
    for idx in range(1, len(residuals)):
        pixels[idx] = pixels[idx - 1] + residuals[idx]
    pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    return pixels.reshape(shape)

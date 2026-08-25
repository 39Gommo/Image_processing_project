"""
Wavelet coding using a hand-written multi-level Haar wavelet transform:
each level replaces pairs of samples with an average (approximation) and a
difference (detail) coefficient, first along rows then along columns.
Small-magnitude detail coefficients are thresholded to zero (lossy
compression) and the remaining coefficients are run-length coded.
"""
import numpy as np
from .rle import rle_encode, rle_decode


def _haar_1d_forward(vec):
    n = len(vec)
    avg = (vec[0::2].astype(np.float64) + vec[1::2].astype(np.float64)) / 2.0
    diff = (vec[0::2].astype(np.float64) - vec[1::2].astype(np.float64)) / 2.0
    return np.concatenate([avg, diff])


def _haar_1d_inverse(vec):
    n = len(vec)
    half = n // 2
    avg, diff = vec[:half], vec[half:]
    out = np.zeros(n, dtype=np.float64)
    out[0::2] = avg + diff
    out[1::2] = avg - diff
    return out


def _haar_2d_forward(img, levels):
    result = img.astype(np.float64).copy()
    h, w = result.shape
    ch, cw = h, w
    for _ in range(levels):
        for r in range(ch):
            result[r, :cw] = _haar_1d_forward(result[r, :cw])
        for c in range(cw):
            result[:ch, c] = _haar_1d_forward(result[:ch, c])
        ch, cw = ch // 2, cw // 2
    return result


def _haar_2d_inverse(coeffs, levels, shape):
    result = coeffs.copy()
    h, w = shape
    sizes = []
    ch, cw = h, w
    for _ in range(levels):
        sizes.append((ch, cw))
        ch, cw = ch // 2, cw // 2

    for ch, cw in reversed(sizes):
        for c in range(cw):
            result[:ch, c] = _haar_1d_inverse(result[:ch, c])
        for r in range(ch):
            result[r, :cw] = _haar_1d_inverse(result[r, :cw])
    return result


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def wavelet_encode(gray_array, levels=2, threshold=4.0):
    h, w = gray_array.shape
    size = max(_next_pow2(h), _next_pow2(w))
    padded = np.zeros((size, size), dtype=np.float64)
    padded[:h, :w] = gray_array

    levels = min(levels, int(np.log2(size)))
    coeffs = _haar_2d_forward(padded, levels)

    # Only the detail sub-bands (everything except the top-left LL
    # approximation block) are zero-mean and get thresholded; the LL block
    # holds actual (0-255-range) averaged intensities and is kept exact.
    ll = size >> levels
    mask = np.ones_like(coeffs, dtype=bool)
    mask[:ll, :ll] = False
    thresholded = coeffs.copy()
    thresholded[mask & (np.abs(coeffs) < threshold)] = 0

    quant = thresholded.copy()
    quant[:ll, :ll] = np.round(np.clip(quant[:ll, :ll], 0, 255))
    quant[mask] = np.round(np.clip(quant[mask], -128, 127)) + 128
    quant = quant.astype(np.uint8)

    rle_payload, bits, rle_info = rle_encode(quant)
    nonzero_ratio = np.mean(thresholded[mask] != 0)

    info = {
        "levels": levels,
        "nonzero_coefficient_ratio": round(float(nonzero_ratio), 3),
        "rle_runs": rle_info["num_runs"],
    }
    payload = {
        "rle_payload": rle_payload,
        "padded_shape": (size, size),
        "orig_shape": (h, w),
        "levels": levels,
        "ll_size": ll,
    }
    return payload, bits, info


def wavelet_decode(payload, shape):
    quant = rle_decode(payload["rle_payload"], payload["padded_shape"])
    ll = payload["ll_size"]

    coeffs = quant.astype(np.float64) - 128
    coeffs[:ll, :ll] = quant[:ll, :ll].astype(np.float64)  # LL band stored without offset

    recon_padded = _haar_2d_inverse(coeffs, payload["levels"], payload["padded_shape"])

    h, w = payload["orig_shape"]
    recon = np.clip(recon_padded[:h, :w], 0, 255).astype(np.uint8)
    return recon

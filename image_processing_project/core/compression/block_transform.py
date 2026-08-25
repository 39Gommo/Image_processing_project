"""
Block Transform Coding using the Discrete Cosine Transform (DCT), applied
JPEG-style on 8x8 blocks: custom DCT-II basis built by hand (no
scipy.fftpack.dct / cv2.dct), followed by quantization and zig-zag-free
run-length coding of the quantized coefficients. This is lossy.
"""
import numpy as np
from .rle import rle_encode, rle_decode

BLOCK = 8

# standard JPEG luminance quantization table
_Q = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float64)


def _dct_matrix(n=BLOCK):
    """Build the n x n DCT-II basis matrix from the textbook formula."""
    C = np.zeros((n, n))
    for k in range(n):
        alpha = np.sqrt(1 / n) if k == 0 else np.sqrt(2 / n)
        for i in range(n):
            C[k, i] = alpha * np.cos((2 * i + 1) * k * np.pi / (2 * n))
    return C


_C = _dct_matrix(BLOCK)


def _dct2(block):
    return _C @ block @ _C.T


def _idct2(coeffs):
    return _C.T @ coeffs @ _C


def _pad_to_multiple(gray_array, block=BLOCK):
    h, w = gray_array.shape
    new_h = int(np.ceil(h / block) * block)
    new_w = int(np.ceil(w / block) * block)
    padded = np.zeros((new_h, new_w), dtype=np.float64)
    padded[:h, :w] = gray_array
    return padded, (h, w)


def dct_encode(gray_array, quality_scale=1.0):
    padded, orig_shape = _pad_to_multiple(gray_array)
    h, w = padded.shape
    quant_all = np.zeros_like(padded, dtype=np.int32)

    for by in range(0, h, BLOCK):
        for bx in range(0, w, BLOCK):
            block = padded[by:by + BLOCK, bx:bx + BLOCK] - 128.0
            coeffs = _dct2(block)
            quant = np.round(coeffs / (_Q * quality_scale)).astype(np.int32)
            quant_all[by:by + BLOCK, bx:bx + BLOCK] = quant

    # entropy-code the quantized coefficients with RLE (many are zero
    # after quantization, which is exactly what makes DCT compression work)
    flat = np.clip(quant_all.flatten() + 128, 0, 255).astype(np.uint8)
    rle_payload, bits, rle_info = rle_encode(flat.reshape(quant_all.shape))

    nonzero_ratio = np.mean(quant_all != 0)
    info = {
        "block_size": f"{BLOCK}x{BLOCK}",
        "nonzero_coefficient_ratio": round(float(nonzero_ratio), 3),
        "rle_runs": rle_info["num_runs"],
    }
    payload = {"rle_payload": rle_payload, "padded_shape": quant_all.shape,
               "orig_shape": orig_shape}
    return payload, bits, info


def dct_decode(payload, shape):
    padded_shape = payload["padded_shape"]
    flat_u8 = rle_decode(payload["rle_payload"], padded_shape)
    quant_all = flat_u8.astype(np.int32) - 128

    h, w = padded_shape
    recon = np.zeros((h, w), dtype=np.float64)
    for by in range(0, h, BLOCK):
        for bx in range(0, w, BLOCK):
            quant = quant_all[by:by + BLOCK, bx:bx + BLOCK]
            coeffs = quant.astype(np.float64) * _Q
            block = _idct2(coeffs) + 128.0
            recon[by:by + BLOCK, bx:bx + BLOCK] = block

    oh, ow = payload["orig_shape"]
    recon = np.clip(recon[:oh, :ow], 0, 255).astype(np.uint8)
    return recon

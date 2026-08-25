"""
Predictive coding (DPCM - Differential Pulse Code Modulation): each pixel
is predicted from its already-known left neighbour (first pixel of each row
falls back to the pixel above it, top-left falls back to 128), the residual
(prediction error) is computed, and the residuals are entropy-coded with
Huffman -- residuals cluster tightly around zero for natural images, so
they compress much better than the raw pixels.
"""
import numpy as np
from .huffman import huffman_encode, huffman_decode


def _predict_and_diff(gray_array):
    h, w = gray_array.shape
    img = gray_array.astype(np.int32)
    residual = np.zeros_like(img)

    residual[:, 0] = img[:, 0] - np.concatenate(([128], img[:-1, 0]))
    residual[:, 1:] = img[:, 1:] - img[:, :-1]
    return residual


def predictive_encode(gray_array):
    residual = _predict_and_diff(gray_array)
    # map signed residuals into 0-255 range (mod 256) so they can be
    # Huffman-coded as bytes, and undone exactly on decode
    mapped = (residual % 256).astype(np.uint8)

    payload, bits, huff_info = huffman_encode(mapped)
    info = {
        "residual_mean_abs": round(float(np.mean(np.abs(residual))), 2),
        **huff_info,
    }
    full_payload = {"huffman": payload, "shape": gray_array.shape}
    return full_payload, bits, info


def predictive_decode(payload, shape):
    # `mapped` holds (residual mod 256) as produced by the encoder. Pixel
    # differences can range over [-255, 255], which does not fit in a
    # single signed byte, so reconstruction must stay in MODULAR (mod 256)
    # arithmetic all the way through rather than "centering" the residual
    # to a signed range -- since every true pixel value is itself already
    # in [0, 255], (previous_pixel + mapped_residual) mod 256 exactly
    # recovers the original pixel regardless of how large the true signed
    # residual was.
    mapped = huffman_decode(payload["huffman"], shape).astype(np.int32)

    h, w = shape
    img = np.zeros(shape, dtype=np.int32)

    # reconstruct column 0 (top-to-bottom using "pixel above" prediction)
    img[0, 0] = (128 + mapped[0, 0]) % 256
    for y in range(1, h):
        img[y, 0] = (img[y - 1, 0] + mapped[y, 0]) % 256

    # reconstruct the rest of each row left-to-right
    for y in range(h):
        for x in range(1, w):
            img[y, x] = (img[y, x - 1] + mapped[y, x]) % 256

    return img.astype(np.uint8)

"""
Bit-plane coding: split the grayscale image into its 8 binary bit-planes
(MSB..LSB) and run-length encode each plane independently.
"""
import numpy as np
from .rle import rle_encode, rle_decode


def bitplane_encode(gray_array):
    planes_payload = []
    total_bits = 0
    plane_sizes = []
    for bit in range(7, -1, -1):
        plane = ((gray_array >> bit) & 1).astype(np.uint8)
        payload, bits, _ = rle_encode(plane)
        planes_payload.append(payload)
        total_bits += bits
        plane_sizes.append(bits)

    info = {"bits_per_plane": plane_sizes,
            "planes": 8}
    payload = {"planes": planes_payload, "shape": gray_array.shape}
    return payload, total_bits, info


def bitplane_decode(payload, shape):
    result = np.zeros(shape, dtype=np.uint16)
    planes = payload["planes"]
    for i, bit in enumerate(range(7, -1, -1)):
        plane = rle_decode(planes[i], shape)
        # rle_decode reconstructs 0/1 values stored as-is (already 0 or 1)
        result |= (plane.astype(np.uint16) << bit)
    return result.astype(np.uint8)

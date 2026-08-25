"""
Affine transformations (translation, scaling, rotation, shear) and cropping.

Each transform builds a 3x3 homogeneous matrix by hand. Warping is done with
INVERSE mapping: for every output pixel we compute where it came from in the
source image (using the inverse of the matrix) and sample it with one of the
custom interpolators from interpolation.py. No cv2.warpAffine / PIL.transform
is used anywhere.
"""
import numpy as np
from .interpolation import SAMPLERS


def translation_matrix(tx, ty):
    return np.array([[1, 0, tx],
                      [0, 1, ty],
                      [0, 0, 1]], dtype=np.float64)


def scaling_matrix(sx, sy):
    return np.array([[sx, 0, 0],
                      [0, sy, 0],
                      [0, 0, 1]], dtype=np.float64)


def rotation_matrix(angle_degrees, cx=0, cy=0):
    theta = np.radians(angle_degrees)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    # rotate about (cx, cy): translate to origin, rotate, translate back
    T1 = translation_matrix(-cx, -cy)
    R = np.array([[cos_t, -sin_t, 0],
                  [sin_t, cos_t, 0],
                  [0, 0, 1]], dtype=np.float64)
    T2 = translation_matrix(cx, cy)
    return T2 @ R @ T1


def shear_x_matrix(shx):
    return np.array([[1, shx, 0],
                      [0, 1, 0],
                      [0, 0, 1]], dtype=np.float64)


def shear_y_matrix(shy):
    return np.array([[1, 0, 0],
                      [shy, 1, 0],
                      [0, 0, 1]], dtype=np.float64)


def apply_affine(img, matrix, out_size=None, method="bilinear", fill=0):
    """
    Warp `img` by the given 3x3 affine matrix.
    out_size: (out_w, out_h) of the destination canvas. Defaults to same
              size as the input image.
    """
    h, w = img.shape[:2]
    out_w, out_h = out_size if out_size else (w, h)

    inv = np.linalg.inv(matrix)

    xs, ys = np.meshgrid(np.arange(out_w), np.arange(out_h))
    ones = np.ones_like(xs)
    dest_coords = np.stack([xs, ys, ones], axis=0).reshape(3, -1).astype(np.float64)

    src_coords = inv @ dest_coords
    src_x = src_coords[0].reshape(out_h, out_w)
    src_y = src_coords[1].reshape(out_h, out_w)

    valid = (src_x >= 0) & (src_x <= w - 1) & (src_y >= 0) & (src_y <= h - 1)

    sampler = SAMPLERS[method]
    sampled = sampler(img, src_x, src_y)

    if img.ndim == 2:
        result = np.full((out_h, out_w), fill, dtype=np.float64)
    else:
        result = np.full((out_h, out_w, img.shape[2]), fill, dtype=np.float64)

    result[valid] = sampled[valid]
    return np.clip(result, 0, 255).astype(np.uint8)


def crop(img, x0, y0, x1, y1):
    """Crop the rectangular region [x0, x1) x [y0, y1) from the image."""
    h, w = img.shape[:2]
    x0, x1 = sorted((max(0, min(x0, w)), max(0, min(x1, w))))
    y0, y1 = sorted((max(0, min(y0, h)), max(0, min(y1, h))))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Invalid crop region.")
    return img[y0:y1, x0:x1].copy()

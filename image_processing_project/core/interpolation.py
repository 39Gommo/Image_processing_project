"""
Custom pixel-sampling / interpolation routines: nearest-neighbor, bilinear
and bicubic. These are written from first principles (no cv2.resize, no
Image.resize / PIL.Image.NEAREST, no ndimage.zoom) and are reused both for
plain resizing and for sampling inside the affine-transform warp.

All functions take:
    img        : (H, W) or (H, W, C) array
    xs, ys     : arrays of source-space coordinates to sample at
                 (same shape, float), NOT necessarily integer / in-bounds
and return an array of sampled values with the same shape as xs (plus the
channel dimension if the input had one).
"""
import numpy as np


def _prep(img):
    if img.ndim == 2:
        return img[:, :, None], True
    return img, False


def _clip_coords(xs, ys, w, h):
    return np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)


def sample_nearest(img, xs, ys):
    img3, squeeze = _prep(img)
    h, w = img3.shape[:2]
    xi = np.round(xs).astype(np.int64)
    yi = np.round(ys).astype(np.int64)
    xi, yi = np.clip(xi, 0, w - 1), np.clip(yi, 0, h - 1)
    out = img3[yi, xi]
    return out[..., 0] if squeeze else out


def sample_bilinear(img, xs, ys):
    img3, squeeze = _prep(img)
    h, w = img3.shape[:2]
    xs, ys = _clip_coords(xs, ys, w, h)

    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)

    dx = (xs - x0)[..., None]
    dy = (ys - y0)[..., None]

    Ia = img3[y0, x0].astype(np.float64)
    Ib = img3[y0, x1].astype(np.float64)
    Ic = img3[y1, x0].astype(np.float64)
    Id = img3[y1, x1].astype(np.float64)

    top = Ia * (1 - dx) + Ib * dx
    bottom = Ic * (1 - dx) + Id * dx
    out = top * (1 - dy) + bottom * dy
    out = np.clip(out, 0, 255)
    return out[..., 0] if squeeze else out


def _cubic_weight(t, a=-0.5):
    """Catmull-Rom style cubic convolution kernel."""
    t = np.abs(t)
    w = np.zeros_like(t)
    m1 = t <= 1
    m2 = (t > 1) & (t < 2)
    w[m1] = (a + 2) * t[m1] ** 3 - (a + 3) * t[m1] ** 2 + 1
    w[m2] = a * t[m2] ** 3 - 5 * a * t[m2] ** 2 + 8 * a * t[m2] - 4 * a
    return w


def sample_bicubic(img, xs, ys):
    img3, squeeze = _prep(img)
    h, w = img3.shape[:2]
    xs, ys = _clip_coords(xs, ys, w, h)

    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)

    out = np.zeros(xs.shape + (img3.shape[2],), dtype=np.float64)
    wsum = np.zeros(xs.shape, dtype=np.float64)

    for m in range(-1, 3):
        for n in range(-1, 3):
            xi = np.clip(x0 + m, 0, w - 1)
            yi = np.clip(y0 + n, 0, h - 1)
            wx = _cubic_weight(xs - (x0 + m))
            wy = _cubic_weight(ys - (y0 + n))
            weight = wx * wy
            out += img3[yi, xi].astype(np.float64) * weight[..., None]
            wsum += weight

    out = out / np.clip(wsum[..., None], 1e-8, None)
    out = np.clip(out, 0, 255)
    return out[..., 0] if squeeze else out


SAMPLERS = {
    "nearest": sample_nearest,
    "bilinear": sample_bilinear,
    "bicubic": sample_bicubic,
}


def resize(img, new_w, new_h, method="nearest"):
    """
    Resize `img` to (new_h, new_w) using the requested interpolation method.
    Uses inverse mapping: for every pixel in the OUTPUT grid, find where it
    falls in the SOURCE grid and sample there.
    """
    h, w = img.shape[:2]
    scale_x = w / new_w
    scale_y = h / new_h

    out_x, out_y = np.meshgrid(np.arange(new_w), np.arange(new_h))
    # sample at the centre of each output pixel, mapped back into source space
    src_x = (out_x + 0.5) * scale_x - 0.5
    src_y = (out_y + 0.5) * scale_y - 0.5

    sampler = SAMPLERS[method]
    result = sampler(img, src_x, src_y)
    return np.clip(result, 0, 255).astype(np.uint8)

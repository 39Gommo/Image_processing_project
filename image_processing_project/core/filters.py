"""
Low-pass and high-pass spatial filters, all built on a single custom 2-D
convolution routine (no cv2.filter2D / cv2.GaussianBlur / cv2.medianBlur /
cv2.Sobel / cv2.Laplacian / scipy.signal.convolve).
"""
import numpy as np


def _pad(img, pad_h, pad_w):
    return np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")


def convolve2d(gray_array, kernel):
    """
    Generic 2-D convolution of a single-channel image with a kernel.
    Implemented by summing shifted, weighted copies of the image (a kernel
    is small, so this is just a handful of array additions -- far faster
    than a raw Python double loop, and still entirely hand-written).
    """
    gray_array = gray_array.astype(np.float64)
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = _pad(gray_array, pad_h, pad_w)
    h, w = gray_array.shape

    result = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            result += kernel[i, j] * padded[i:i + h, j:j + w]
    return result


def gaussian_kernel(size, sigma):
    """Build a size x size Gaussian kernel from the Gaussian formula, normalized to sum to 1."""
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / np.sum(kernel)
    return kernel


def gaussian_filter(gray_array, size=19, sigma=3):
    kernel = gaussian_kernel(size, sigma)
    result = convolve2d(gray_array, kernel)
    return np.clip(result, 0, 255).astype(np.uint8)


def median_filter(gray_array, size=7):
    """
    Sliding-window median filter using the MEDIAN basic operation, applied
    over a size x size neighbourhood using a strided sliding-window view
    (no cv2.medianBlur).
    """
    pad = size // 2
    padded = _pad(gray_array.astype(np.float64), pad, pad)
    h, w = gray_array.shape

    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    result = np.median(windows, axis=(-2, -1))
    return np.clip(result, 0, 255).astype(np.uint8)


def laplacian_filter(gray_array):
    """Second-derivative (Laplacian) high-pass filter."""
    kernel = np.array([[0, 1, 0],
                        [1, -4, 1],
                        [0, 1, 0]], dtype=np.float64)
    result = convolve2d(gray_array, kernel)
    # shift/scale so the edges are visible on a 0-255 image
    result = np.abs(result)
    result = result / (result.max() + 1e-8) * 255
    return result.astype(np.uint8)


def sobel_filter(gray_array):
    """First-derivative Sobel edge filter (gradient magnitude)."""
    kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1],
                   [0, 0, 0],
                   [1, 2, 1]], dtype=np.float64)
    gx = convolve2d(gray_array, kx)
    gy = convolve2d(gray_array, ky)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    magnitude = magnitude / (magnitude.max() + 1e-8) * 255
    return magnitude.astype(np.uint8)


def gradient_filter(gray_array):
    """Simple first-derivative gradient filter (forward difference)."""
    kx = np.array([[-1, 1]], dtype=np.float64)
    ky = np.array([[-1], [1]], dtype=np.float64)
    gx = convolve2d(gray_array, kx)
    gy = convolve2d(gray_array, ky)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    magnitude = magnitude / (magnitude.max() + 1e-8) * 255
    return magnitude.astype(np.uint8)

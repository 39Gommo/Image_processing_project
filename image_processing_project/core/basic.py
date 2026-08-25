"""
Basic point operations: grayscale conversion and binary (threshold) conversion.

Implemented with plain arithmetic / sum / min / max operations only -- no
cv2.cvtColor, no Image.convert('L'), no cv2.threshold.
"""
import numpy as np


def to_grayscale(rgb_array):
    """
    Convert an (H, W, 3) RGB image to a single-channel grayscale image
    using the standard luminance weighting. This is just a weighted SUM
    over the three channels, computed by hand.
    """
    r = rgb_array[:, :, 0].astype(np.float64)
    g = rgb_array[:, :, 1].astype(np.float64)
    b = rgb_array[:, :, 2].astype(np.float64)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(gray, 0, 255).astype(np.uint8)


def average_threshold(gray_array):
    """
    Compute a threshold as the AVERAGE pixel intensity of the image
    (sum of all pixels / number of pixels).
    """
    total = 0
    count = gray_array.size
    total = np.sum(gray_array.astype(np.float64))  # explicit "sum" primitive
    return total / count


def to_binary(gray_array, threshold=None):
    """
    Convert a grayscale image to a binary (0/255) image using a threshold.
    If no threshold is supplied, the average-intensity threshold is used.
    Returns (binary_image, threshold_used).
    """
    if threshold is None:
        threshold = average_threshold(gray_array)
    binary = np.where(gray_array >= threshold, 255, 0).astype(np.uint8)
    return binary, threshold


def evaluate_average_threshold(gray_array, threshold):
    """
    Judge whether the mean-intensity threshold is a *good* threshold for
    this particular image, by comparing the between-class variance obtained
    at this threshold against the best possible between-class variance over
    all 256 candidate thresholds (this is exactly the criterion Otsu's
    method optimises). Returns a dict with the verdict and supporting
    numbers so the GUI can show a justification.
    """
    hist = np.array([np.sum(gray_array == i) for i in range(256)], dtype=np.float64)
    total = gray_array.size
    prob = hist / total

    def between_class_variance(t):
        w0 = np.sum(prob[:t + 1])
        w1 = np.sum(prob[t + 1:])
        if w0 == 0 or w1 == 0:
            return 0.0
        levels = np.arange(256)
        mu0 = np.sum(levels[:t + 1] * prob[:t + 1]) / w0
        mu1 = np.sum(levels[t + 1:] * prob[t + 1:]) / w1
        return w0 * w1 * (mu0 - mu1) ** 2

    t_mean = int(round(threshold))
    var_mean = between_class_variance(min(max(t_mean, 0), 255))

    best_t, best_var = 0, -1
    for t in range(256):
        v = between_class_variance(t)
        if v > best_var:
            best_var, best_t = v, t

    ratio = var_mean / best_var if best_var > 0 else 1.0
    is_good = ratio >= 0.9  # within 10% of the theoretically best split

    verdict = (
        "The average-intensity threshold is a GOOD approximation of the optimal "
        "separating threshold for this image."
        if is_good else
        "The average-intensity threshold is SUB-OPTIMAL for this image: the "
        "histogram is likely not well split into two balanced modes around the mean."
    )

    return {
        "mean_threshold": round(threshold, 2),
        "optimal_threshold": best_t,
        "between_class_variance_at_mean": round(var_mean, 2),
        "best_between_class_variance": round(best_var, 2),
        "quality_ratio": round(ratio, 3),
        "verdict": verdict,
    }

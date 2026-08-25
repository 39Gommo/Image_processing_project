"""
Histogram computation, quality assessment, and histogram equalization --
implemented from scratch (no cv2.calcHist / cv2.equalizeHist / ImageOps.equalize).
"""
import numpy as np


def compute_histogram(gray_array):
    """Return a length-256 array: count of pixels at each intensity level."""
    hist = np.zeros(256, dtype=np.int64)
    for level in range(256):
        hist[level] = np.sum(gray_array == level)  # basic "sum" primitive
    return hist


def evaluate_histogram(hist):
    """
    Decide whether a histogram indicates a "good" (well-exposed, high
    contrast, well spread) image or a "poor" one (narrow/concentrated,
    low contrast), and explain why.
    """
    total = np.sum(hist)
    levels = np.arange(256)
    mean = np.sum(levels * hist) / total
    variance = np.sum(hist * (levels - mean) ** 2) / total
    std = np.sqrt(variance)

    nonzero_levels = np.sum(hist > 0)
    spread_ratio = nonzero_levels / 256.0

    # fraction of pixels crammed into the busiest 10% of the intensity range
    sorted_hist = np.sort(hist)[::-1]
    top10 = sorted_hist[:26]
    concentration = np.sum(top10) / total

    is_good = std > 40 and spread_ratio > 0.5 and concentration < 0.85

    if is_good:
        verdict = ("GOOD histogram: intensities are spread widely across the "
                    "0-255 range with reasonable standard deviation, indicating "
                    "good contrast and exposure.")
    else:
        reasons = []
        if std <= 40:
            reasons.append("low standard deviation (low contrast)")
        if spread_ratio <= 0.5:
            reasons.append("intensities occupy less than half the available levels")
        if concentration >= 0.85:
            reasons.append("pixels are heavily concentrated in a narrow band")
        verdict = "POOR histogram: " + ", ".join(reasons) + "."

    return {
        "mean": round(float(mean), 2),
        "std_dev": round(float(std), 2),
        "levels_used": int(nonzero_levels),
        "concentration_top10pct": round(float(concentration), 3),
        "verdict": verdict,
    }


def histogram_equalization(gray_array):
    """
    Classic histogram equalization via the cumulative distribution function,
    computed manually (running/cumulative sum of the histogram).
    """
    hist = compute_histogram(gray_array)
    total = gray_array.size

    cdf = np.zeros(256, dtype=np.float64)
    running = 0
    for i in range(256):
        running += hist[i]
        cdf[i] = running

    cdf_min = cdf[cdf > 0].min()
    lut = np.round((cdf - cdf_min) / (total - cdf_min) * 255).astype(np.uint8)
    lut = np.clip(lut, 0, 255)

    equalized = lut[gray_array]
    return equalized

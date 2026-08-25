"""
Image I/O helpers.

Loading a file from disk and turning a numpy array into something Tkinter
can draw are unavoidably "library" operations (no way to decode a PNG/JPEG
byte stream by hand in a course project). Every *processing* operation in
the rest of the package, however, is implemented from scratch on top of the
plain numpy array these functions return.
"""
import numpy as np
from PIL import Image, ImageTk
import os


def load_image(path):
    """Load an image from disk and return it as an (H, W, 3) uint8 array."""
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)


def save_image(array, path):
    """Save an (H, W) or (H, W, 3) uint8 array to disk."""
    array = np.clip(array, 0, 255).astype(np.uint8)
    Image.fromarray(array).save(path)


def array_to_photoimage(array, max_size=None):
    """
    Convert a numpy array (grayscale or RGB) into an ImageTk.PhotoImage
    that can be placed on a Tkinter canvas/label.
    """
    array = np.clip(array, 0, 255).astype(np.uint8)
    img = Image.fromarray(array)
    if max_size is not None:
        img.thumbnail(max_size, Image.LANCZOS)
    return ImageTk.PhotoImage(img)


def get_image_info(array, filepath=None):
    """
    Return basic information about a loaded image: resolution, number of
    pixels, number of channels/type, and file size on disk if available.
    """
    if array.ndim == 2:
        h, w = array.shape
        channels = 1
        kind = "Grayscale"
    else:
        h, w, channels = array.shape
        kind = "Color (RGB)" if channels == 3 else f"{channels}-channel"

    info = {
        "Resolution": f"{w} x {h} px",
        "Total pixels": f"{w * h:,}",
        "Type": kind,
        "Data type": str(array.dtype),
    }
    if filepath and os.path.exists(filepath):
        size_bytes = os.path.getsize(filepath)
        info["File size"] = f"{size_bytes / 1024:.1f} KB"
    else:
        # in-memory raw size estimate
        info["Raw size (uncompressed)"] = f"{array.nbytes / 1024:.1f} KB"
    return info

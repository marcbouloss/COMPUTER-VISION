import cv2
import numpy as np
from typing import Tuple


def preprocess(image_path: str) -> np.ndarray:
    """Convert an input photo to a clean binary image (backward-compatible API)."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    return preprocess_array(img)


def preprocess_array(img: np.ndarray) -> np.ndarray:
    """Same as preprocess() but accepts an already-loaded numpy array."""
    _gray, binary = preprocess_full(img)
    return binary


def preprocess_full(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (gray, binary) for the input photo.

    `binary` is a clean white-on-black mask used for character detection.
    `gray` is a denoised grayscale image with the same calibration as `binary`
    — kept available for callers that want grayscale crops.
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    binary = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=11,
        C=2,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return blurred, binary

"""HOG feature extraction (Dalal and Triggs, 2005)."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog


def extract_hog_features(image_bgr: np.ndarray, orientations: int = 9,
                         pixels_per_cell: tuple[int, int] = (8, 8),
                         cells_per_block: tuple[int, int] = (2, 2),
                         resize_to: tuple[int, int] = (64, 64)) -> tuple[np.ndarray, np.ndarray]:
    """Resize to resize_to, convert to grayscale and compute HOG.

    With the defaults a 64x64 patch gives a 1,764-dimensional vector.
    Returns (feature_vector, hog_visualisation).
    """
    img = cv2.resize(image_bgr, resize_to, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    features, hog_image = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True,
    )
    return features, hog_image

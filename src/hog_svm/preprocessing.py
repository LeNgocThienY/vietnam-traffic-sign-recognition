"""Image preprocessing: median denoising followed by contrast-adaptive CLAHE."""
from __future__ import annotations

import cv2
import numpy as np


def apply_median_filter(image_bgr: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Remove salt-and-pepper noise while keeping sign edges sharp."""
    return cv2.medianBlur(image_bgr, kernel_size)


def compute_dynamic_clip_limit(l_channel: np.ndarray) -> tuple[float, float]:
    """Choose the CLAHE clip limit from the contrast of the L channel (Vieira, 2024).

    Low-contrast images (std < 50) get 4.0, medium (< 100) 2.0, high 1.0.
    Returns (clip_limit, std).
    """
    std = float(np.std(l_channel))
    if std < 50:
        clip_limit = 4.0
    elif std < 100:
        clip_limit = 2.0
    else:
        clip_limit = 1.0
    return clip_limit, std


def apply_clahe_lab(image_bgr: np.ndarray, tile_grid_size: tuple[int, int] = (8, 8)
                    ) -> tuple[np.ndarray, float, float]:
    """Apply CLAHE to the L channel in LAB space so colours are not shifted.

    Returns (enhanced_bgr, clip_limit, l_channel_std).
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)

    clip_limit, std = compute_dynamic_clip_limit(l_channel)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab_enhanced = cv2.merge([clahe.apply(l_channel), a, b])

    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR), clip_limit, std


def preprocess(image_bgr: np.ndarray, kernel_size: int = 3,
               tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Full preprocessing step: median filter, then dynamic CLAHE."""
    denoised = apply_median_filter(image_bgr, kernel_size=kernel_size)
    enhanced, _, _ = apply_clahe_lab(denoised, tile_grid_size=tile_grid_size)
    return enhanced

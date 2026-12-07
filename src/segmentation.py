"""HSV colour segmentation of red, yellow and blue sign regions."""
from __future__ import annotations

import cv2
import numpy as np

# Three HSV threshold sets studied in notebook 02: wide, standard and narrow.
HSV_RANGES = {
    1: {  # wide
        "red1":   ([0, 50, 50],   [15, 255, 255]),
        "red2":   ([165, 50, 50], [180, 255, 255]),
        "yellow": ([15, 50, 50],  [35, 255, 255]),
        "blue":   ([90, 50, 50],  [130, 255, 255]),
    },
    2: {  # standard
        "red1":   ([0, 70, 70],   [10, 255, 255]),
        "red2":   ([170, 70, 70], [180, 255, 255]),
        "yellow": ([20, 70, 70],  [30, 255, 255]),
        "blue":   ([100, 70, 70], [125, 255, 255]),
    },
    3: {  # narrow
        "red1":   ([0, 100, 100],   [5, 255, 255]),
        "red2":   ([175, 100, 100], [180, 255, 255]),
        "yellow": ([22, 100, 100],  [28, 255, 255]),
        "blue":   ([105, 100, 100], [115, 255, 255]),
    },
}


def get_hsv_ranges(set_number: int) -> dict:
    """HSV lower / upper bounds for one of the threshold sets (1, 2 or 3)."""
    if set_number not in HSV_RANGES:
        raise ValueError(f"Unknown HSV set: {set_number}")
    return HSV_RANGES[set_number]


def generate_combined_mask(img_hsv: np.ndarray, ranges: dict
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Threshold an HSV image. Returns (combined, red, blue, yellow) binary masks."""
    def in_range(key):
        lower, upper = ranges[key]
        return cv2.inRange(img_hsv, np.array(lower), np.array(upper))

    mask_red = cv2.bitwise_or(in_range("red1"), in_range("red2"))
    mask_yellow = in_range("yellow")
    mask_blue = in_range("blue")

    combined = cv2.bitwise_or(cv2.bitwise_or(mask_red, mask_yellow), mask_blue)
    return combined, mask_red, mask_blue, mask_yellow


def build_achromatic_mask(img_hsv: np.ndarray, s_max: int = 40, v_white_min: int = 150,
                          v_black_max: int = 80) -> np.ndarray:
    """Mask of white and black pixels (low saturation or low value)."""
    _, s, v = cv2.split(img_hsv)
    white = (s <= s_max) & (v >= v_white_min)
    black = v <= v_black_max
    mask = np.zeros_like(s, dtype=np.uint8)
    mask[white | black] = 255
    return mask


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Fill the inside of every external contour, e.g. the white centre of a red ring."""
    filled = mask.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def segment_by_color(image_bgr: np.ndarray, set_number: int = 2, include_achromatic: bool = False,
                     achromatic_dilate_ksize: int = 9, fill_holes: bool = False
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Segment sign colours. Returns (segmented_bgr, binary_mask)."""
    img_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    combined_mask, _, _, _ = generate_combined_mask(img_hsv, get_hsv_ranges(set_number))

    if include_achromatic:
        achromatic_mask = build_achromatic_mask(img_hsv)
        if achromatic_dilate_ksize and achromatic_dilate_ksize > 1:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (achromatic_dilate_ksize, achromatic_dilate_ksize)
            )
            achromatic_mask = cv2.dilate(achromatic_mask, kernel)
        combined_mask = cv2.bitwise_or(combined_mask, achromatic_mask)

    if fill_holes:
        combined_mask = fill_mask_holes(combined_mask)

    segmented = cv2.bitwise_and(image_bgr, image_bgr, mask=combined_mask)
    return segmented, combined_mask

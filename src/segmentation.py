# Module phân đoạn màu HSV cho biển báo giao thông (Task 2)
import cv2
import numpy as np


def get_hsv_ranges(set_number):
    ranges_by_set = {
        1: {  # Dải rộng
            "red1":   ([0, 50, 50],   [15, 255, 255]),
            "red2":   ([165, 50, 50], [180, 255, 255]),
            "yellow": ([15, 50, 50],  [35, 255, 255]),
            "blue":   ([90, 50, 50],  [130, 255, 255]),
        },
        2: {  # Dải tiêu chuẩn (đang dùng tốt nhất)
            "red1":   ([0, 70, 70],   [10, 255, 255]),
            "red2":   ([170, 70, 70], [180, 255, 255]),
            "yellow": ([20, 70, 70],  [30, 255, 255]),
            "blue":   ([100, 70, 70], [125, 255, 255]),
        },
        3: {  # Dải hẹp
            "red1":   ([0, 100, 100],   [5, 255, 255]),
            "red2":   ([175, 100, 100], [180, 255, 255]),
            "yellow": ([22, 100, 100],  [28, 255, 255]),
            "blue":   ([105, 100, 100], [115, 255, 255]),
        },
    }
    if set_number not in ranges_by_set:
        raise ValueError(f"set_number không hợp lệ: {set_number}")
    return ranges_by_set[set_number]


def generate_combined_mask(img_hsv, ranges):
    lower_r1, upper_r1 = ranges["red1"]
    lower_r2, upper_r2 = ranges["red2"]
    lower_y, upper_y = ranges["yellow"]
    lower_b, upper_b = ranges["blue"]

    mask_red = cv2.bitwise_or(
        cv2.inRange(img_hsv, np.array(lower_r1), np.array(upper_r1)),
        cv2.inRange(img_hsv, np.array(lower_r2), np.array(upper_r2))
    )
    mask_yellow = cv2.inRange(img_hsv, np.array(lower_y), np.array(upper_y))
    mask_blue   = cv2.inRange(img_hsv, np.array(lower_b), np.array(upper_b))

    combined = cv2.bitwise_or(cv2.bitwise_or(mask_red, mask_yellow), mask_blue)
    return combined, mask_red, mask_blue, mask_yellow


def segment_task2(image_bgr, set_number=2, include_achromatic=False,
                   achromatic_dilate_ksize=9, fill_holes=False):
    img_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    ranges = get_hsv_ranges(set_number)
    combined_mask, _, _, _ = generate_combined_mask(img_hsv, ranges)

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


def build_achromatic_mask(img_hsv, s_max=40, v_white_min=150, v_black_max=80):
    h, s, v = cv2.split(img_hsv)
    white = (s <= s_max) & (v >= v_white_min)
    black = v <= v_black_max
    mask = np.zeros_like(s, dtype=np.uint8)
    mask[white | black] = 255
    return mask


def fill_mask_holes(mask):
    filled = mask.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def build_sign_color_mask(image_bgr, set_number=1, include_achromatic=False, fill_holes=False):
    _, combined_mask = segment_task2(
        image_bgr,
        set_number=set_number,
        include_achromatic=include_achromatic,
        achromatic_dilate_ksize=0,
        fill_holes=fill_holes,
    )
    return combined_mask
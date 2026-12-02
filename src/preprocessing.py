# Module tiền xử lý ảnh: Median Filter + Dynamic CLAHE (Task 1)
import cv2
import numpy as np


def apply_median_filter(image_bgr, kernel_size=3):
    """Lọc nhiễu bằng Median Filter."""
    return cv2.medianBlur(image_bgr, kernel_size)


def compute_dynamic_clip_limit(l_channel):
    """
    Tính clipLimit động dựa trên độ lệch chuẩn của kênh L (LAB).
    Theo nghiên cứu Vieira (2024).
    """
    std = float(np.std(l_channel))

    if std < 50:
        clip_limit = 4.0
    elif std < 100:
        clip_limit = 2.0
    else:
        clip_limit = 1.0

    return clip_limit, std


def apply_clahe_lab(image_bgr, tile_grid_size=(8, 8)):
    """
    Tăng cường tương phản bằng CLAHE động trên kênh L (không gian LAB).
    clipLimit được tính tự động theo độ lệch chuẩn của kênh L.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clip_limit, std = compute_dynamic_clip_limit(l)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l)

    lab_enhanced = cv2.merge([l_enhanced, a, b])
    enhanced_bgr = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    return enhanced_bgr, clip_limit, std


def preprocess_task1(image_bgr, kernel_size=3, tile_grid_size=(8, 8)):
    """
    Pipeline tiền xử lý Task 1:
    Median Filter → Dynamic CLAHE
    """
    # Bước 1: Median Filter
    denoised = apply_median_filter(image_bgr, kernel_size=kernel_size)
    
    # Bước 2: Dynamic CLAHE
    enhanced, _, _ = apply_clahe_lab(denoised, tile_grid_size=tile_grid_size)
    
    return enhanced
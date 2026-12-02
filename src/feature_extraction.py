import cv2
import numpy as np
from skimage.feature import hog


def extract_hog_features(image_bgr, orientations=9, pixels_per_cell=(8, 8),
                          cells_per_block=(2, 2), resize_to=(64, 64)):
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

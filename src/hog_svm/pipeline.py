"""End-to-end inference: image -> candidate ROIs -> HOG -> two-stage SVM -> detections."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.config import load_pipeline_config
from src.hog_svm.candidates import propose_candidates
from src.hog_svm.classifier import load_model, predict_proba_safe
from src.hog_svm.features import extract_hog_features
from src.hog_svm.preprocessing import preprocess
from src.hog_svm.roi import apply_nms, extract_rois, merge_candidates
from src.hog_svm.segmentation import segment_by_color
from src.hog_svm.shapes import detect_circles, detect_polygons, preprocess_for_hough, preprocess_for_polygon


def _debug_color_mask(enhanced: np.ndarray, cfg: dict) -> np.ndarray:
    """Colour mask shown in notebooks and debug output. It does not affect detection."""
    set_number = cfg["debug_mask_set_number"]
    _, mask = segment_by_color(
        enhanced, set_number=set_number,
        include_achromatic=cfg.get("include_achromatic", False),
        achromatic_dilate_ksize=cfg.get("achromatic_dilate_ksize", 9),
        fill_holes=cfg.get("fill_holes", True),
    )
    if cfg.get("union_hsv_sets"):
        other = 2 if set_number != 2 else 1
        _, mask2 = segment_by_color(enhanced, set_number=other, include_achromatic=False,
                                    fill_holes=cfg.get("fill_holes", True))
        mask = cv2.bitwise_or(mask, mask2)
    return mask


def process_image_to_rois(image_bgr: np.ndarray, params: dict
                          ) -> tuple[np.ndarray, np.ndarray, dict, list[dict], list[dict]]:
    """Run every stage before classification.

    Returns (enhanced_image, debug_mask, proposals_by_method, rois, rejected_candidates).
    """
    enhanced = preprocess(image_bgr, **params["preprocessing"])

    cand = params["candidates"]
    proposal_boxes, proposals_by_method = propose_candidates(
        enhanced, iou_thresh=cand.get("nms_iou_thresh", 0.4),
        hsv_set=cand["hsv_set"], mser_delta=cand["mser_delta"],
        canny_low=cand["canny_low"], canny_high=cand["canny_high"],
        hsv_ar_range=cand["hsv_ar_range"], hsv_min_extent=cand["hsv_min_extent"],
        mser_ar_range=cand["mser_ar_range"], mser_min_extent=cand["mser_min_extent"],
        hsv_min_area=cand.get("hsv_min_area", 300), mser_min_wh=cand.get("mser_min_wh", 15),
        edge_min_area=cand.get("edge_min_area", 300),
    )
    contour_items = [{"bounding_box": [x, y, w, h], "source": "contour"} for x, y, w, h in proposal_boxes]
    mask_debug = _debug_color_mask(enhanced, params["color_mask"])

    shapes = params["shapes"]
    gray_poly = preprocess_for_polygon(enhanced)
    shape_items = (
        detect_circles(preprocess_for_hough(enhanced), image_bgr=enhanced, **shapes["circle"])
        + detect_polygons(gray_poly, image_bgr=enhanced, target_sides=3, **shapes["triangle"])
        + detect_polygons(gray_poly, image_bgr=enhanced, target_sides=4, **shapes["rectangle"])
    )

    # merge_candidates() keeps everything; apply_nms() alone decides which
    # candidates survive (IoU, then source priority and confidence).
    roi_cfg = params["roi"]
    merged = apply_nms(merge_candidates(contour_items, shape_items),
                       iou_threshold=roi_cfg.get("nms_iou_threshold", 0.4))

    rois, rejected = extract_rois(
        enhanced, merged,
        min_w=roi_cfg["min_w"], min_h=roi_cfg["min_h"],
        min_aspect_ratio=roi_cfg["min_aspect_ratio"], max_aspect_ratio=roi_cfg["max_aspect_ratio"],
    )
    return enhanced, mask_debug, proposals_by_method, rois, rejected


def sign_probability(clf_bin, scaler_bin, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Probability that each ROI is a sign (class 1), with labels."""
    X = scaler_bin.transform(feats)
    pred = clf_bin.predict(X)
    if hasattr(clf_bin, "predict_proba"):
        try:
            proba = clf_bin.predict_proba(X)
            classes = list(clf_bin.classes_)
            p_sign = proba[:, classes.index(1)] if 1 in classes else proba.max(axis=1)
            return p_sign, pred
        except (AttributeError, ValueError, NotImplementedError):
            pass
    labels, conf = predict_proba_safe(clf_bin, scaler_bin, feats)
    return np.where(labels == 1, conf, 1.0 - conf), labels


def classify_rois(rois: list[dict], params: dict, clf_bin, scaler_bin, clf_multi, scaler_multi
                  ) -> list[dict]:
    """Stage 1 keeps ROIs that look like signs, stage 2 names the sign type.

    Returns detections with bounding_box (x, y, w, h), predicted_class,
    confidence (stage 2) and bin_confidence (stage 1).
    """
    if not rois:
        return []

    resize_to = params["roi"]["resize"]
    hog_params = params["hog"]["hog_params"]
    bin_thr = params["classifier"]["bin_confidence_threshold"]
    multi_thr = params["classifier"]["multi_confidence_threshold"]

    feats = np.array([
        extract_hog_features(roi["crop"], resize_to=resize_to, visualize=False, **hog_params)[0]
        for roi in rois
    ], dtype=np.float32)

    p_sign, _ = sign_probability(clf_bin, scaler_bin, feats)
    sign_idx = np.where(p_sign >= bin_thr)[0]
    if len(sign_idx) == 0:
        return []

    pred_multi, conf_multi = predict_proba_safe(clf_multi, scaler_multi, feats[sign_idx])
    results = [
        {
            "bounding_box": rois[idx]["bounding_box"],
            "predicted_class": int(pred_class),
            "confidence": float(conf),
            "bin_confidence": float(p_sign[idx]),
        }
        for idx, pred_class, conf in zip(sign_idx, pred_multi, conf_multi, strict=True)
        if conf >= multi_thr and pred_class != -1  # -1: stage 2 rejects it as background
    ]
    nms_iou = params["classifier"].get("detection_nms_iou", params["roi"].get("nms_iou_threshold", 0.4))
    return apply_nms(results, iou_threshold=nms_iou, prioritize_source=False)


def _load_or_fail(path: str | Path, stage: str):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{stage} model not found at {path}. "
                                "Download it from GitHub Releases or run scripts/train.py.")
    return load_model(path)


def run_pipeline_on_image(image_path: str | Path, project_root: str | Path | None = None,
                          model_bin=None, scaler_bin=None, model_multi=None, scaler_multi=None,
                          return_debug: bool = False, params: dict | None = None):
    """Detect and classify the signs in one image file.

    Models are loaded from the paths in config.yaml unless passed in, and
    params (from load_pipeline_config) can be given to override the config.
    Returns (enhanced_image, debug_mask, detections), plus a debug dict when
    return_debug=True.
    """
    if params is None:
        params, _, _ = load_pipeline_config(project_root)
    if model_bin is None or scaler_bin is None:
        model_bin, scaler_bin = _load_or_fail(params["classifier"]["model_bin_path"], "Stage 1")
    if model_multi is None or scaler_multi is None:
        model_multi, scaler_multi = _load_or_fail(params["classifier"]["model_multi_path"], "Stage 2")

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")

    enhanced, mask_debug, proposals, rois, rejected = process_image_to_rois(image_bgr, params)
    detections = classify_rois(rois, params, model_bin, scaler_bin, model_multi, scaler_multi)

    if return_debug:
        return enhanced, mask_debug, detections, {"union_components": proposals, "rejected_rois": rejected}
    return enhanced, mask_debug, detections


class HogSvmDetector:
    """The full classical pipeline with both SVMs loaded once.

    Models come from model_dir when given, otherwise from the paths in config.yaml.
    """

    def __init__(self, model_dir: str | Path | None = None, params: dict | None = None,
                 project_root: str | Path | None = None):
        self.params = params if params is not None else load_pipeline_config(project_root)[0]
        clf = self.params["classifier"]
        bin_path, multi_path = clf["model_bin_path"], clf["model_multi_path"]
        if model_dir is not None:
            bin_path = Path(model_dir) / Path(bin_path).name
            multi_path = Path(model_dir) / Path(multi_path).name
        model_bin, scaler_bin = _load_or_fail(bin_path, "Stage 1")
        model_multi, scaler_multi = _load_or_fail(multi_path, "Stage 2")
        self.models = dict(model_bin=model_bin, scaler_bin=scaler_bin,
                           model_multi=model_multi, scaler_multi=scaler_multi)

    def __call__(self, image_path: str | Path) -> list[dict]:
        """Detections with bounding_box (x, y, w, h), predicted_class, confidence and bin_confidence."""
        return run_pipeline_on_image(image_path, params=self.params, **self.models)[2]

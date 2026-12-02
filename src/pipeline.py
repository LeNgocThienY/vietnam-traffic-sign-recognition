from pathlib import Path
import cv2
import numpy as np

from src.data_loader import load_config
from src.preprocessing import preprocess_task1
from src.segmentation import segment_task2
from src.task2_union import build_union_boxes
from src.feature_extraction import extract_hog_features
from src.classifier import load_model, predict_proba_safe
from src.roi_extraction import extract_rois, merge_candidates, apply_nms
from src.hough_detection import preprocess_for_hough, detect_circles
from src.polygon_detection import preprocess_for_polygon, detect_polygons


def load_pipeline_config(project_root=None):
    cfg, project_root, config_path = load_config(project_root)

    # Tên section khớp đúng thứ tự notebook 01..06 (xem 03_task3_shape_verification.ipynb,
    # 04_task4_roi.ipynb, 05_task5_hog.ipynb, 06_task6_svm.ipynb -- mỗi notebook tự ghi
    # cfg["taskN"] = ... khi lưu config.yaml, nên phải đọc lại đúng taskN đó).
    t1 = cfg.get("task1", {})
    t2 = cfg.get("task2", {})
    t2_union = cfg.get("task2_union", {})
    t3_shape = cfg.get("task3_shape", {})
    t4 = cfg.get("task4", {})
    t5 = cfg.get("task5", {})
    t6 = cfg.get("task6", {})
    hog_cfg = t5.get("hog_params", {})

    default_circle = dict(dp=1.2, min_dist=30, param1=120, param2=40, min_radius=10, max_radius=100)
    default_triangle = dict(approx_eps_ratio=0.12, max_side_ratio=5.0, min_red_ratio=None, min_yellow_fill=0.0)
    default_rectangle = dict(approx_eps_ratio=0.1, min_extent=0.70, max_aspect=5.0, angle_tol=None)

    params = {
        "task1": dict(
            kernel_size=t1.get("median_kernel", 3),
            tile_grid_size=tuple(t1.get("tile_grid_size", [8, 8])),
        ),
        "task2": dict(
            debug_mask_set_number=t2.get("hsv_set", 1),
            union_hsv_sets=bool(t2.get("union_hsv_sets", True)),
            include_achromatic=bool(t2.get("include_achromatic", False)),
            achromatic_dilate_ksize=int(t2.get("achromatic_dilate_ksize", 9)),
            fill_holes=bool(t2.get("fill_holes", True)),
        ),
        "task2_union": dict(
            nms_iou_thresh=t2_union.get("nms_iou_thresh", 0.4),
            hsv_ar_range=tuple(t2_union.get("hsv_ar_range", [0.4, 2.5])),
            hsv_min_extent=t2_union.get("hsv_min_extent", 0.25),
            mser_ar_range=tuple(t2_union.get("mser_ar_range", [0.6, 1.6])),
            mser_min_extent=t2_union.get("mser_min_extent", 0.2),
            hsv_set=t2_union.get("hsv_set_used", 1),
            mser_delta=t2_union.get("mser_delta_used", 5),
            canny_low=t2_union.get("canny_low_used", 50),
            canny_high=t2_union.get("canny_high_used", 150),
        ),
        "task3_shape": dict(
            circle={**default_circle, **t3_shape.get("circle", {})},
            triangle={**default_triangle, **t3_shape.get("triangle", {})},
            rectangle={**default_rectangle, **t3_shape.get("rectangle", {})},
        ),
        "task4": dict(
            min_w=t4.get("min_w", 10),
            min_h=t4.get("min_h", 10),
            min_aspect_ratio=t4.get("min_aspect_ratio", 0.4),
            max_aspect_ratio=t4.get("max_aspect_ratio", 2.5),
            resize=tuple(t4.get("resize", [64, 64])),
            nms_iou_threshold=t4.get("nms_iou_threshold", 0.4),
            # containment_threshold / min_size_ratio_for_containment: đã bỏ khỏi
            # config — chưa từng được khảo sát/tune ở 04_task4_roi.ipynb (chỉ là
            # default chưa qua kiểm chứng), nên không override apply_nms() nữa;
            # để nó tự dùng default nội tại trong roi_extraction.py.
        ),
        "task5": dict(
            hog_params=dict(
                orientations=hog_cfg.get("orientations", 9),
                pixels_per_cell=tuple(hog_cfg.get("pixels_per_cell", [8, 8])),
                cells_per_block=tuple(hog_cfg.get("cells_per_block", [2, 2])),
            ),
        ),
        "task6": dict(
            model_bin_path=t6.get(
                "model_bin_path",
                str(project_root / "outputs" / "models" / "svm_binary.joblib"),
            ),
            model_multi_path=t6.get(
                "model_multi_path",
                str(project_root / "outputs" / "models" / "svm_multiclass.joblib"),
            ),
            bin_confidence_threshold=t6.get(
                "bin_thr", t6.get("bin_confidence_threshold", 0.20)
            ),
            multi_confidence_threshold=t6.get(
                "multi_thr", t6.get("multi_confidence_threshold", 0.15)
            ),
        ),
    }
    # Đường dẫn model trong config.yaml có thể là tương đối -> resolve theo project_root
    for key in ("model_bin_path", "model_multi_path"):
        model_path = Path(params["task6"][key])
        if not model_path.is_absolute():
            params["task6"][key] = str(Path(project_root) / model_path)
    return params, project_root, config_path


def process_image_to_rois(image_bgr, params):
    enhanced = preprocess_task1(image_bgr, **params["task1"])
    union_nms_thr = params["task2_union"].get("nms_iou_thresh", 0.4)

    union_boxes, union_components = build_union_boxes(
        enhanced, iou_thresh=union_nms_thr,
        hsv_set=params["task2_union"]["hsv_set"],
        mser_delta=params["task2_union"]["mser_delta"],
        canny_low=params["task2_union"]["canny_low"],
        canny_high=params["task2_union"]["canny_high"],
        hsv_ar_range=params["task2_union"]["hsv_ar_range"],
        hsv_min_extent=params["task2_union"]["hsv_min_extent"],
        mser_ar_range=params["task2_union"]["mser_ar_range"],
        mser_min_extent=params["task2_union"]["mser_min_extent"],
    )
    contour_items = [
        {"bounding_box": [x, y, w, h], "source": "contour"}
        for (x, y, w, h) in union_boxes
    ]
    # debug_mask_set_number chỉ dùng để dựng mask_debug (ảnh hiển thị bên dưới),
    # không ảnh hưởng candidate box thật (union_boxes ở trên).
    debug_set_number = params["task2"]["debug_mask_set_number"]
    include_achromatic = params["task2"].get("include_achromatic", False)
    dilate_k = params["task2"].get("achromatic_dilate_ksize", 9)
    fill_holes = params["task2"].get("fill_holes", True)
    _, mask_debug = segment_task2(
        enhanced,
        set_number=debug_set_number,
        include_achromatic=include_achromatic,
        achromatic_dilate_ksize=dilate_k,
        fill_holes=fill_holes,
    )
    if params["task2"].get("union_hsv_sets"):
        other = 2 if debug_set_number != 2 else 1
        _, mask2 = segment_task2(
            enhanced, set_number=other, include_achromatic=False, fill_holes=fill_holes,
        )
        mask_debug = cv2.bitwise_or(mask_debug, mask2)

    gray_hough = preprocess_for_hough(enhanced)
    circle_items = detect_circles(gray_hough, image_bgr=enhanced, **params["task3_shape"]["circle"])

    gray_poly = preprocess_for_polygon(enhanced)
    triangle_items = detect_polygons(
        gray_poly, image_bgr=enhanced, target_sides=3, **params["task3_shape"]["triangle"]
    )
    rectangle_items = detect_polygons(
        gray_poly, image_bgr=enhanced, target_sides=4, **params["task3_shape"]["rectangle"]
    )
    shape_items = circle_items + triangle_items + rectangle_items

    nms_thr = params["task4"].get("nms_iou_threshold", 0.4)
    # KHÔNG truyền iou_dedup_threshold ở đây: merge_candidates() mặc định không
    # lọc gì trước NMS (xem docstring trong roi_extraction.py) để apply_nms()
    # -- vốn đã có IoU + containment + ưu tiên nguồn -- là nơi DUY NHẤT quyết
    # định loại candidate nào. Truyền iou_dedup_threshold=nms_thr ở đây sẽ âm
    # thầm xoá bớt candidate Task 3 trước khi tới apply_nms, khác với hành vi
    # đã khảo sát/kiểm chứng ở 04.ipynb (load_merged_items).
    merged_items = merge_candidates(contour_items, shape_items)
    merged_items = apply_nms(merged_items, iou_threshold=nms_thr)

    rois, rejected = extract_rois(
        enhanced, merged_items,
        min_w=params["task4"]["min_w"],
        min_h=params["task4"]["min_h"],
        min_aspect_ratio=params["task4"]["min_aspect_ratio"],
        max_aspect_ratio=params["task4"]["max_aspect_ratio"],
    )
    return enhanced, mask_debug, union_components, rois, rejected


def _binary_sign_proba(clf_bin, scaler_bin, feats):
    X = scaler_bin.transform(feats)
    pred = clf_bin.predict(X)
    if hasattr(clf_bin, "predict_proba"):
        try:
            proba = clf_bin.predict_proba(X)
            classes = list(clf_bin.classes_)
            if 1 in classes:
                p_sign = proba[:, classes.index(1)]
            else:
                p_sign = proba.max(axis=1)
            return p_sign, pred
        except Exception:
            pass
    labels, conf = predict_proba_safe(clf_bin, scaler_bin, feats)
    p_sign = np.where(labels == 1, conf, 1.0 - conf)
    return p_sign, labels


def classify_rois(rois, params, clf_bin, scaler_bin, clf_multi, scaler_multi):
    if not rois:
        return []

    resize_to = params["task4"]["resize"]
    hog_params = params["task5"]["hog_params"]
    bin_thr = params["task6"]["bin_confidence_threshold"]
    multi_thr = params["task6"]["multi_confidence_threshold"]

    feats = []
    for roi in rois:
        crop = roi["crop"]
        crop_resized = cv2.resize(crop, resize_to, interpolation=cv2.INTER_AREA)
        hog_feat, _ = extract_hog_features(crop_resized, resize_to=resize_to, **hog_params)
        feats.append(hog_feat)
    feats = np.array(feats)

    p_sign, _ = _binary_sign_proba(clf_bin, scaler_bin, feats)
    sign_mask = p_sign >= bin_thr
    sign_idx = np.where(sign_mask)[0]

    if len(sign_idx) == 0:
        return []

    pred_multi, conf_multi = predict_proba_safe(clf_multi, scaler_multi, feats[sign_idx])

    results = []
    for idx, pred_class, conf in zip(sign_idx, pred_multi, conf_multi):
        if conf < multi_thr:
            continue
        results.append({
            "bounding_box": rois[idx]["bounding_box"],
            "predicted_class": int(pred_class),
            "confidence": float(conf),
            "bin_confidence": float(p_sign[idx]),
        })
    final_thr = params["task4"].get("nms_iou_threshold", 0.4)
    results = apply_nms(results, iou_threshold=final_thr, prioritize_source=False)

    return results

def run_pipeline_on_image(image_path, project_root=None,
                           model_bin=None, scaler_bin=None,
                           model_multi=None, scaler_multi=None,
                           return_debug=False):
    params, project_root, _ = load_pipeline_config(project_root)

    if model_bin is None or scaler_bin is None:
        bin_path = Path(params["task6"]["model_bin_path"])
        if not bin_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy mô hình Tầng 1 tại {bin_path}. Hãy chạy xong 06_task6_svm.ipynb trước."
            )
        model_bin, scaler_bin = load_model(bin_path)

    if model_multi is None or scaler_multi is None:
        multi_path = Path(params["task6"]["model_multi_path"])
        if not multi_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy mô hình Tầng 2 tại {multi_path}. Hãy chạy xong 06_task6_svm.ipynb trước."
            )
        model_multi, scaler_multi = load_model(multi_path)

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")

    enhanced, mask_debug, union_components, rois, rejected = process_image_to_rois(image_bgr, params)
    detections = classify_rois(rois, params, model_bin, scaler_bin, model_multi, scaler_multi)

    if return_debug:
        debug_info = {"union_components": union_components, "rejected_rois": rejected}
        return enhanced, mask_debug, detections, debug_info

    return enhanced, mask_debug, detections


from PIL import Image, ImageDraw, ImageFont

_VN_FONT_CACHE = {}

def _get_vn_font(size=18):
    if size in _VN_FONT_CACHE:
        return _VN_FONT_CACHE[size]
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    font = None
    for path in candidates:
        if Path(path).exists():
            font = ImageFont.truetype(path, size)
            break
    if font is None:
        font = ImageFont.load_default()
    _VN_FONT_CACHE[size] = font
    return font


def draw_detections(image_bgr, detections, class_names=None, color=(0, 255, 0)):
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    font = _get_vn_font(18)
    color_rgb = (color[2], color[1], color[0])

    for det in detections:
        x, y, w, h = det["bounding_box"]
        cls = det["predicted_class"]
        conf = det.get("confidence")
        base = class_names[cls] if class_names and 0 <= cls < len(class_names) else str(cls)
        label = f"{base} {conf:.2f}" if conf is not None else base

        draw.rectangle([x, y, x + w, y + h], outline=color_rgb, width=2)
        draw.text((x, max(y - 22, 0)), label, font=font, fill=color_rgb)

    result_rgb = np.array(pil_img)
    return cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np


def show_images(images, titles, figsize=(18, 5)):
    """Hiển thị nhiều ảnh song song, mỗi ảnh kèm tiêu đề."""
    fig, axes = plt.subplots(1, len(images), figsize=figsize)
    if len(images) == 1:
        axes = [axes]
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def draw_boxes(img_bgr, boxes, color=(0, 255, 0), thickness=2):
    """Vẽ danh sách box (x, y, w, h) lên bản sao của ảnh."""
    vis = img_bgr.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)
    return vis


def read_label_boxes(label_path, image_shape):
    """Đọc GT bbox từ file label (hỗ trợ YOLO normalized [0,1] hoặc pixel tuyệt đối).

    Trả về list dict: {"x1","y1","x2","y2","w","h","area","class"}.
    """
    label_path = Path(label_path)
    img_h, img_w = image_shape[:2]
    if not label_path.exists():
        return []

    boxes = []
    with open(label_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    for line in lines:
        parts = line.replace(",", " ").split()
        try:
            nums = [float(x) for x in parts]
        except ValueError:
            continue

        cls_id = None
        if len(nums) >= 5:
            cls_id = int(nums[0])
            a, b, c, d = nums[1:5]
        elif len(nums) == 4:
            a, b, c, d = nums
        else:
            continue

        if max(a, b, c, d) <= 1.0:
            cx, cy = a * img_w, b * img_h
            w, h = c * img_w, d * img_h
            x1, y1 = cx - w / 2, cy - h / 2
        else:
            x1, y1, w, h = a, b, c, d

        x2, y2 = x1 + w, y1 + h
        x1 = int(np.clip(round(x1), 0, img_w - 1))
        y1 = int(np.clip(round(y1), 0, img_h - 1))
        x2 = int(np.clip(round(x2), 0, img_w - 1))
        y2 = int(np.clip(round(y2), 0, img_h - 1))

        boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                      "w": x2 - x1, "h": y2 - y1, "area": (x2 - x1) * (y2 - y1),
                      "class": cls_id})
    return boxes


def boxes_xywh_to_xyxy(boxes):
    """Chuyển list box (x, y, w, h) -> (x1, y1, x2, y2)."""
    return [(x, y, x + w, y + h) for (x, y, w, h) in boxes]


def compute_iou(boxA, boxB):
    """Tính IoU giữa 2 box dạng (x1, y1, x2, y2)."""
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


def is_size_matched_containment(box_a, box_b, containment_threshold=0.8, min_size_ratio=0.4):
    def area(box):
        x1, y1, x2, y2 = box
        return max(0, x2 - x1) * max(0, y2 - y1)

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a, area_b = area(box_a), area(box_b)
    min_area, max_area = min(area_a, area_b), max(area_a, area_b)
    if min_area <= 0:
        return False
    overlap_ratio = inter / min_area
    size_ratio = min_area / max_area if max_area > 0 else 0.0
    return overlap_ratio >= containment_threshold and size_ratio >= min_size_ratio


def is_size_matched_containment_xywh(box_a, box_b, containment_threshold=0.8, min_size_ratio=0.4):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    return is_size_matched_containment(
        (ax, ay, ax + aw, ay + ah), (bx, by, bx + bw, by + bh),
        containment_threshold, min_size_ratio,
    )


def match_boxes(pred_boxes, gt_boxes, iou_threshold=0.3):
    pairs = []
    for gi, gt in enumerate(gt_boxes):
        for pi, pred in enumerate(pred_boxes):
            iou = compute_iou(gt, pred)
            if iou >= iou_threshold:
                pairs.append((iou, gi, pi))
    pairs.sort(reverse=True)

    matched_gt, matched_pred = set(), set()
    for iou, gi, pi in pairs:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)

    return len(matched_gt), len(gt_boxes), len(pred_boxes)

def evaluate_boxes(eval_paths, label_dir, box_fn, iou_threshold=0.3):
    total_matched = total_gt = total_pred = 0
    n_images_with_gt = 0

    for path in eval_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        gt_boxes = read_label_boxes(label_dir / f"{path.stem}.txt", img.shape)
        if not gt_boxes:
            continue
        n_images_with_gt += 1

        pred_boxes = boxes_xywh_to_xyxy(box_fn(img))
        gt_boxes_xyxy = [(g["x1"], g["y1"], g["x2"], g["y2"]) for g in gt_boxes]

        n_matched, n_gt, n_pred = match_boxes(pred_boxes, gt_boxes_xyxy, iou_threshold)
        total_matched += n_matched
        total_gt += n_gt
        total_pred += n_pred

    return {
        "recall": total_matched / total_gt if total_gt else 0.0,
        "precision": total_matched / total_pred if total_pred else 0.0,
        "avg_pred": total_pred / n_images_with_gt if n_images_with_gt else 0.0,
        "n_images": n_images_with_gt,
    }


def print_eval_table(results, label_width=22):
    print(f"{'Phuong an':<{label_width}} | {'Recall (IoU>=0.3)':<20} | {'Precision':<12} | {'Avg box/anh':<14} | {'So anh co GT'}")
    print("-" * (label_width + 75))
    for label, r in results.items():
        print(f"{label:<{label_width}} | {r['recall']:<20.4f} | {r['precision']:<12.4f} | {r['avg_pred']:<14.2f} | {r['n_images']}")
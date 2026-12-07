"""Dataset helpers: image / label pairing, train-val split and ROI labelling."""
from pathlib import Path

from src.utils import compute_iou, read_label_boxes

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def list_images(image_dir):
    return sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def read_split(split_file):
    with open(split_file, encoding="utf-8") as f:
        return {Path(line.strip()).stem for line in f if line.strip()}


def split_images(image_paths, val_stems):
    """Split by source image: images listed in val_stems go to validation, the rest to training."""
    train = [p for p in image_paths if p.stem not in val_stems]
    val = [p for p in image_paths if p.stem in val_stems]
    return train, val


def load_ground_truth(label_path, image_shape):
    """Return [(class_id, (x1, y1, x2, y2)), ...] in pixel coordinates."""
    return [
        (b["class"], (b["x1"], b["y1"], b["x2"], b["y2"]))
        for b in read_label_boxes(label_path, image_shape)
        if b.get("class") is not None
    ]


def label_rois(rois, ground_truth, iou_threshold=0.5):
    """Assign each ROI the class of its best-matching ground-truth box, or -1 for background."""
    labelled = []
    for roi in rois:
        x, y, w, h = roi["bounding_box"]
        box = (x, y, x + w, y + h)
        best_iou, best_cls = 0.0, -1
        for cls, gt_box in ground_truth:
            iou = compute_iou(box, gt_box)
            if iou > best_iou:
                best_iou, best_cls = iou, cls
        labelled.append((roi, best_cls if best_iou >= iou_threshold else -1, best_iou))
    return labelled

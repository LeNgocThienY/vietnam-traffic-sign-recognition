"""Read and write config.yaml, and turn it into the parameters used by the pipeline.

config.yaml has one section per pipeline stage. Each notebook writes the
values it tuned into its own section:

    preprocessing  01_preprocessing.ipynb
    color_mask     02_candidate_detection.ipynb (debug mask only)
    candidates     02_candidate_detection.ipynb
    shapes         03_shape_verification.ipynb
    roi            04_roi_extraction.ipynb
    hog            05_hog_features.ipynb
    classifier     06_svm_classifier.ipynb
"""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def find_project_root(start: str | Path | None = None) -> Path:
    """Folder that holds config.yaml: start (default: cwd) or its parent when run from notebooks/."""
    current = Path(start) if start is not None else Path.cwd()
    return current.parent if current.name == "notebooks" else current


def load_config(project_root: str | Path | None = None) -> tuple[dict, Path, Path]:
    """Return (raw_config, project_root, config_path)."""
    project_root = find_project_root(project_root)
    config_path = project_root / "config.yaml"
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg, project_root, config_path


class _ConfigDumper(yaml.SafeDumper):
    """Block-style mappings with short inline lists, e.g. `resize: [64, 64]`."""


_ConfigDumper.add_representer(
    list, lambda dumper, value: dumper.represent_sequence("tag:yaml.org,2002:seq", value, flow_style=True)
)


def _to_plain(obj):
    """Convert tuples and NumPy scalars to plain Python types for safe YAML output."""
    if isinstance(obj, (tuple, list)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        return obj.item()
    return obj


def save_config(cfg: dict, config_path: str | Path) -> None:
    """Write the config back, keeping the file's header comment and section order."""
    config_path = Path(config_path)
    header = ""
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            header = "".join(line for line in f if line.startswith("#"))

    sections = [
        yaml.dump({key: value}, Dumper=_ConfigDumper, allow_unicode=True,
                  default_flow_style=False, sort_keys=False)
        for key, value in _to_plain(cfg).items()
    ]
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(sections))


_DEFAULT_CIRCLE = dict(dp=1.2, min_dist=30, param1=120, param2=40, min_radius=10, max_radius=100)
_DEFAULT_TRIANGLE = dict(approx_eps_ratio=0.12, max_side_ratio=5.0, min_red_ratio=None, min_yellow_fill=0.0)
_DEFAULT_RECTANGLE = dict(approx_eps_ratio=0.1, min_extent=0.70, max_aspect=5.0, angle_tol=None)


def load_pipeline_config(project_root: str | Path | None = None) -> tuple[dict, Path, Path]:
    """Build the inference parameters from config.yaml, filling in defaults.

    Returns (params, project_root, config_path). Model paths are resolved
    against project_root.
    """
    cfg, project_root, config_path = load_config(project_root)
    pre = cfg.get("preprocessing", {})
    color = cfg.get("color_mask", {})
    cand = cfg.get("candidates", {})
    shapes = cfg.get("shapes", {})
    roi = cfg.get("roi", {})
    hog = cfg.get("hog", {}).get("hog_params", {})
    clf = cfg.get("classifier", {})

    params = {
        "preprocessing": dict(
            kernel_size=pre.get("median_kernel", 3),
            tile_grid_size=tuple(pre.get("tile_grid_size", [8, 8])),
        ),
        "color_mask": dict(
            debug_mask_set_number=color.get("hsv_set", 1),
            union_hsv_sets=bool(color.get("union_hsv_sets", True)),
            include_achromatic=bool(color.get("include_achromatic", False)),
            achromatic_dilate_ksize=int(color.get("achromatic_dilate_ksize", 9)),
            fill_holes=bool(color.get("fill_holes", True)),
        ),
        "candidates": dict(
            nms_iou_thresh=cand.get("nms_iou_thresh", 0.4),
            hsv_ar_range=tuple(cand.get("hsv_ar_range", [0.4, 2.5])),
            hsv_min_extent=cand.get("hsv_min_extent", 0.25),
            mser_ar_range=tuple(cand.get("mser_ar_range", [0.6, 1.6])),
            mser_min_extent=cand.get("mser_min_extent", 0.2),
            hsv_set=cand.get("hsv_set_used", 1),
            mser_delta=cand.get("mser_delta_used", 5),
            canny_low=cand.get("canny_low_used", 50),
            canny_high=cand.get("canny_high_used", 150),
            hsv_min_area=cand.get("hsv_min_area", 300),
            mser_min_wh=cand.get("mser_min_wh", 15),
            edge_min_area=cand.get("edge_min_area", 300),
        ),
        "shapes": dict(
            circle={**_DEFAULT_CIRCLE, **shapes.get("circle", {})},
            triangle={**_DEFAULT_TRIANGLE, **shapes.get("triangle", {})},
            rectangle={**_DEFAULT_RECTANGLE, **shapes.get("rectangle", {})},
        ),
        "roi": dict(
            min_w=roi.get("min_w", 10),
            min_h=roi.get("min_h", 10),
            min_aspect_ratio=roi.get("min_aspect_ratio", 0.4),
            max_aspect_ratio=roi.get("max_aspect_ratio", 2.5),
            resize=tuple(roi.get("resize", [64, 64])),
            nms_iou_threshold=roi.get("nms_iou_threshold", 0.4),
        ),
        "hog": dict(
            hog_params=dict(
                orientations=hog.get("orientations", 9),
                pixels_per_cell=tuple(hog.get("pixels_per_cell", [8, 8])),
                cells_per_block=tuple(hog.get("cells_per_block", [2, 2])),
            ),
        ),
        "classifier": dict(
            model_bin_path=clf.get("model_bin_path", "outputs/models/svm_binary.joblib"),
            model_multi_path=clf.get("model_multi_path", "outputs/models/svm_multiclass.joblib"),
            bin_confidence_threshold=clf.get("bin_thr", 0.20),
            multi_confidence_threshold=clf.get("multi_thr", 0.15),
            detection_nms_iou=clf.get("detection_nms_iou", roi.get("nms_iou_threshold", 0.4)),
        ),
    }
    for key in ("model_bin_path", "model_multi_path"):
        path = Path(params["classifier"][key])
        params["classifier"][key] = str(path if path.is_absolute() else project_root / path)
    return params, project_root, config_path

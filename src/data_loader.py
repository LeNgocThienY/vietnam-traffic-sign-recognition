# Module load dữ liệu: đọc config, liệt kê ảnh/nhãn, đọc ảnh đã xử lý.
from pathlib import Path
import yaml
import cv2
import numpy as np


def load_config(project_root=None):
    if project_root is None:
        current = Path.cwd()
        project_root = current.parent if current.name == "notebooks" else current

    config_path = project_root / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    return cfg, project_root, config_path


def get_image_dirs(cfg, project_root):
    image_dir = project_root / cfg["paths"]["data_raw"] / "images"
    label_dir = project_root / cfg["paths"]["data_raw"] / "labels"
    return image_dir, label_dir


def list_image_paths(image_dir, valid_ext=(".jpg", ".jpeg", ".png")):
    return sorted([
        p for p in Path(image_dir).iterdir()
        if p.suffix.lower() in valid_ext
    ])


def load_image(path):
    return cv2.imread(str(path))


def load_processed_image(path, processed_dir):
    processed_path = Path(processed_dir) / Path(path).name
    return cv2.imread(str(processed_path))

def save_config(cfg, config_path):
    def _sanitize(obj):
        if isinstance(obj, (tuple, list)):
            return [_sanitize(v) for v in obj]
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        return obj

    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(_sanitize(cfg), f, allow_unicode=True, default_flow_style=False)
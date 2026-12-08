"""Locate model files in outputs/models, downloading them from the latest GitHub Release if missing."""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
RELEASE_URL = "https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/latest/download"

YOLO_WEIGHTS = "yolov8n_vnst.pt"
SVM_BINARY = "svm_binary.joblib"
SVM_MULTICLASS = "svm_multiclass.joblib"

log = logging.getLogger(__name__)


def get_weights(filename: str, model_dir: str | Path = MODEL_DIR, download: bool = True) -> Path:
    """Return the path of a model file, downloading it from GitHub Releases when it is missing.

    Raises FileNotFoundError if the file is absent and cannot be downloaded.
    """
    path = Path(model_dir) / filename
    if path.exists():
        return path
    if download:
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading %s from %s", filename, RELEASE_URL)
        try:
            urllib.request.urlretrieve(f"{RELEASE_URL}/{filename}", path)
            return path
        except OSError as exc:
            path.unlink(missing_ok=True)
            log.warning("Could not download %s: %s", filename, exc)
    raise FileNotFoundError(f"{filename} not found in {path.parent}. Download it from "
                            f"{RELEASE_URL.rsplit('/', 2)[0]} and put it there.")

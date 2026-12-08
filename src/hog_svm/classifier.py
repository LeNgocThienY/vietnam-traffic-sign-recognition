"""SVM training, evaluation and persistence for the two-stage classifier.

Stage 1 is a calibrated linear SVM (fast filter), stage 2 an RBF-SVM (sign type).

Every model is stored together with its StandardScaler, because SVMs are
sensitive to feature scale and the same scaling must be applied at inference.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC


def train_svm(X_train: np.ndarray, y_train: np.ndarray, kernel: str = "rbf", C: float = 1.0,
              gamma: str | float = "scale", class_weight: str | None = "balanced",
              probability: bool = True, random_state: int = 42) -> tuple[SVC, StandardScaler]:
    """Standardise the features and fit an SVC. Returns (classifier, scaler)."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    clf = SVC(
        kernel=kernel,
        C=C,
        gamma=gamma,
        class_weight=class_weight,
        decision_function_shape="ovr",
        probability=probability,
        random_state=random_state,
    )
    clf.fit(X_train_scaled, y_train)
    return clf, scaler


def train_linear_svm(X_train: np.ndarray, y_train: np.ndarray, C: float = 0.01,
                     class_weight: str | None = "balanced", random_state: int = 42
                     ) -> tuple[CalibratedClassifierCV, StandardScaler]:
    """Linear SVM with sigmoid-calibrated probabilities. Returns (classifier, scaler).

    Scoring is a single dot product per sample, so it stays fast when the
    pipeline proposes hundreds of regions per image.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    svm = LinearSVC(C=C, class_weight=class_weight, dual="auto", max_iter=5000, random_state=random_state)
    clf = CalibratedClassifierCV(svm, method="sigmoid", cv=3)
    clf.fit(X_scaled, y_train)
    return clf, scaler


def tune_svm(X_train: np.ndarray, y_train: np.ndarray, param_grid: dict | None = None,
             scoring: str = "f1_macro", cv: int = 3, class_weight: str | None = "balanced",
             n_jobs: int = -1, random_state: int = 42) -> tuple[dict, float]:
    """Grid search C and gamma of an RBF-SVM with stratified k-fold cross-validation.

    The scaler sits inside the cross-validated pipeline, so each fold is scaled
    with statistics from its own training part only. Returns (best_params, best_score).
    """
    if param_grid is None:
        param_grid = {"svc__C": [0.5, 1.0, 2.0, 5.0, 10.0], "svc__gamma": ["scale", 0.001, 0.01]}
    _, counts = np.unique(y_train, return_counts=True)
    n_splits = max(2, min(cv, int(counts.min())))
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight=class_weight,
                                                random_state=random_state))
    search = GridSearchCV(model, param_grid, scoring=scoring, n_jobs=n_jobs,
                          cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state))
    search.fit(X_train, y_train)
    params = {k.removeprefix("svc__"): v for k, v in search.best_params_.items()}
    return params, float(search.best_score_)


def evaluate_svm(clf: SVC, scaler: StandardScaler, X: np.ndarray, y: np.ndarray) -> dict:
    """Accuracy, macro F1, text report, confusion matrix and predictions."""
    X_scaled = scaler.transform(X)
    y_pred = clf.predict(X_scaled)

    return {
        "accuracy": accuracy_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro", zero_division=0),
        "report": classification_report(y, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y, y_pred),
        "y_pred": y_pred,
    }


def predict_proba_safe(clf: SVC, scaler: StandardScaler, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, confidence), using predict_proba when available.

    Falls back to a sigmoid / softmax of the decision function for models
    trained without probability estimates.
    """
    X_scaled = scaler.transform(X)

    if hasattr(clf, "predict_proba"):
        try:
            proba = clf.predict_proba(X_scaled)
            idx = proba.argmax(axis=1)
            labels = clf.classes_[idx]
            conf = proba[np.arange(len(idx)), idx]
            return labels, conf
        except (AttributeError, ValueError, NotImplementedError):
            pass

    labels = clf.predict(X_scaled)
    if hasattr(clf, "decision_function"):
        df = clf.decision_function(X_scaled)
        if df.ndim == 1:
            conf = 1.0 / (1.0 + np.exp(-np.abs(df)))
        else:
            e = np.exp(df - df.max(axis=1, keepdims=True))
            conf = (e / e.sum(axis=1, keepdims=True)).max(axis=1)
        return labels, conf

    return labels, np.ones(len(labels), dtype=float)


def save_model(clf: SVC, scaler: StandardScaler, path: str | Path) -> None:
    joblib.dump({"model": clf, "scaler": scaler}, path, compress=3)


def load_model(path: str | Path) -> tuple[SVC, StandardScaler]:
    """Load a {"model", "scaler"} bundle written by save_model()."""
    data = joblib.load(path)
    return data["model"], data["scaler"]

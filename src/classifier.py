# Module huấn luyện và đánh giá SVM multi-class cho phân loại biển báo (Task 7).
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import joblib


def train_svm(X_train, y_train, kernel="rbf", C=1.0, gamma="scale",
              class_weight="balanced", probability=True, random_state=42):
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


def tune_svm(X_train, y_train, param_grid=None, scoring="f1_macro",
             cv=3, n_jobs=-1, class_weight="balanced", probability=True,
             random_state=42):

    if param_grid is None:
        param_grid = {
            "C": [0.5, 1.0, 2.0, 5.0, 10.0],
            "gamma": ["scale", 0.001, 0.01],
        }

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    # StratifiedKFold cần mỗi lớp >= n_splits mẫu
    counts = np.bincount(y_train[y_train >= 0]) if (y_train >= 0).any() else []
    if len(counts) > 0:
        min_class = int(counts[counts > 0].min()) if (counts > 0).any() else 2
    else:
        # binary labels 0/1
        _, cnt = np.unique(y_train, return_counts=True)
        min_class = int(cnt.min())
    n_splits = max(2, min(int(cv), min_class))

    base = SVC(
        kernel="rbf",
        class_weight=class_weight,
        decision_function_shape="ovr",
        probability=probability,
        random_state=random_state,
    )
    gs = GridSearchCV(
        base,
        param_grid=param_grid,
        scoring=scoring,
        cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state),
        n_jobs=n_jobs,
        refit=True,
    )
    gs.fit(X_scaled, y_train)
    return gs.best_estimator_, scaler, gs.best_params_, float(gs.best_score_)


def evaluate_svm(clf, scaler, X, y):
    X_scaled = scaler.transform(X)
    y_pred = clf.predict(X_scaled)

    return {
        "accuracy": accuracy_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro", zero_division=0),
        "report": classification_report(y, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y, y_pred),
        "y_pred": y_pred,
    }


def predict_proba_safe(clf, scaler, X):
    X_scaled = scaler.transform(X)

    if hasattr(clf, "predict_proba"):
        try:
            proba = clf.predict_proba(X_scaled)
            idx = proba.argmax(axis=1)
            labels = clf.classes_[idx]
            conf = proba[np.arange(len(idx)), idx]
            return labels, conf
        except Exception:
            pass

    labels = clf.predict(X_scaled)
    # Fallback: margin decision function
    if hasattr(clf, "decision_function"):
        df = clf.decision_function(X_scaled)
        if df.ndim == 1:
            conf = 1.0 / (1.0 + np.exp(-np.abs(df)))
        else:
            e = np.exp(df - df.max(axis=1, keepdims=True))
            conf = (e / e.sum(axis=1, keepdims=True)).max(axis=1)
        return labels, conf

    return labels, np.ones(len(labels), dtype=float)


def save_model(clf, scaler, path):
    joblib.dump({"model": clf, "scaler": scaler}, path, compress=3)


def load_model(path):
    data = joblib.load(path)
    return data["model"], data["scaler"]

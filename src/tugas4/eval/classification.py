import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from tugas4.common.dataset import iter_split


def evaluate_classification(predictor, root: str, split: str, names: list[str]) -> dict:
    y_true, y_pred, times = [], [], []
    for image, class_id in iter_split(root, split):
        res = predictor.predict(image)
        y_true.append(names[class_id])
        y_pred.append(res.label if res.label is not None else "__none__")
        times.append(res.time_ms)

    return {
        "n_images": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=names, average="macro", zero_division=0),
        "mean_time_ms": float(np.mean(times)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=names),
    }
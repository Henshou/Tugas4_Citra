from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from tugas4.common.labels import load_split

FAIL = -1


def compute_metrics(y_true, y_pred, n_classes: int) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(n_classes))
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels + [FAIL])[:n_classes]  # (n, n+1)
    return {"accuracy": acc, "macro_f1": f1, "confusion": cm}


def plot_confusion(cm: np.ndarray, class_names: list[str], path: Path, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(class_names)
    cols = class_names + ["gagal"]
    size = max(5, 0.28 * n + 2)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n + 1), cols, rotation=90, fontsize=max(5, 9 - n // 12))
    ax.set_yticks(range(n), class_names, fontsize=max(5, 9 - n // 12))
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Ground truth")
    ax.set_title(title)
    if n <= 10:
        for i in range(n):
            for j in range(n + 1):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_classifier(clf, root: str, class_names: list[str], split: str, out_dir: str, tag: str) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name_to_id = {n: i for i, n in enumerate(class_names)}
    rows, y_true, y_pred = [], [], []

    first = next(load_split(root, split), None)
    if first is not None:
        clf.predict(first[1], with_visuals=False)

    for path, img, cls, _box in load_split(root, split):
        pred = clf.predict(img, with_visuals=False)  # anotasi tidak dikirim ke model
        pid = name_to_id.get(pred.label, FAIL) if pred.label is not None else FAIL
        y_true.append(cls)
        y_pred.append(pid)
        rows.append({
            "file": path.name,
            "true": class_names[cls],
            "pred": pred.label if pred.label is not None else "gagal",
            "confidence": pred.confidence,
            "correct": int(pid == cls),
            "time_ms": pred.time_ms,
        })

    m = compute_metrics(y_true, y_pred, len(class_names))
    df = pd.DataFrame(rows)
    df.to_csv(out / f"{tag}_predictions.csv", index=False)
    pd.DataFrame(m["confusion"], index=class_names, columns=class_names + ["gagal"]).to_csv(
        out / f"{tag}_confusion.csv")
    plot_confusion(m["confusion"], class_names, out / f"{tag}_confusion.png",
                   f"{tag} | acc={m['accuracy']:.3f} | macro-F1={m['macro_f1']:.3f}")
    summary = {
        "n_images": len(df),
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "time_ms_mean": float(df.time_ms.mean()),
        "time_ms_median": float(df.time_ms.median()),
        "n_failed": int((df.pred == "gagal").sum()),
    }
    pd.Series(summary).to_json(out / f"{tag}_summary.json", indent=2)
    return summary

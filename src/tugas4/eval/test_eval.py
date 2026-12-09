import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tugas4.common.dataset import load_class_names
from tugas4.eval.classification import evaluate_classification
from tugas4.eval.detection import eval_map
from tugas4.yolo.predict import YoloPredict
from tugas4.yolo.train import DATASETS, ROOT, make_yaml


def save_cm(cm, names, path):
    fig, ax = plt.subplots(figsize=(6, 6) if len(names) < 10 else (16, 16))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6 if len(names) > 10 else 10)
    ax.set_yticks(range(len(names)), names, fontsize=6 if len(names) > 10 else 10)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=["rps", "cards"])
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    a = ap.parse_args()

    data_yaml = make_yaml(a.problem)
    names = load_class_names(str(data_yaml))
    root = str(ROOT / "data" / DATASETS[a.problem])
    weights = str(ROOT / "models" / f"{a.problem}_yolo.pt")

    p = YoloPredict(weights, conf=a.conf, iou=a.iou)
    p.load()
    r = evaluate_classification(p, root, a.split, names)
    d = eval_map(weights, str(data_yaml), "val" if a.split == "valid" else "test")

    out = ROOT / "results"; out.mkdir(exist_ok=True)
    tag = f"{a.problem}_yolo_{a.split}"
    save_cm(r.pop("confusion_matrix"), names, out / f"{tag}_cm.png")
    summary = {**r, **d, "conf": a.conf, "iou": a.iou}
    (out / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
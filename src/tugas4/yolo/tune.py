import argparse
import csv
import itertools

from tugas4.common.dataset import load_class_names
from tugas4.eval.classification import evaluate_classification
from tugas4.yolo.predict import YoloPredict
from tugas4.yolo.train import DATASETS, ROOT, make_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=["rps", "cards"])
    a = ap.parse_args()

    names = load_class_names(str(make_yaml(a.problem)))
    root = str(ROOT / "data" / DATASETS[a.problem])
    p = YoloPredict(str(ROOT / "models" / f"{a.problem}_yolo.pt"))
    p.load()  

    rows = []
    for conf, iou in itertools.product([0.1, 0.25, 0.5], [0.5, 0.7]):
        p.conf, p.iou = conf, iou
        r = evaluate_classification(p, root, "valid", names) 
        rows.append({"conf": conf, "iou": iou, "accuracy": r["accuracy"],
                     "macro_f1": r["macro_f1"], "mean_time_ms": r["mean_time_ms"]})
        print(rows[-1])

    out = ROOT / "results" / f"{a.problem}_tuning.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    best = max(rows, key=lambda r: (r["accuracy"], r["macro_f1"]))
    print("Terbaik di valid:", best)


if __name__ == "__main__":
    main()
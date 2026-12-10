"""Evaluasi metode klasik (HOG+SVM/kNN) pada valid/test.

    uv run python -m tugas4.eval.classic_eval rps   --split valid
    uv run python -m tugas4.eval.classic_eval cards --split valid

    uv run python -m tugas4.eval.classic_eval rps   --split test
    uv run python -m tugas4.eval.classic_eval cards --split test

Jalankan valid dulu, baru test sekali di akhir. Test hanya untuk evaluasi akhir, jangan dipakai untuk memutuskan perubahan kode
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from tugas4.common.dataset import load_class_names
from tugas4.common.evaluation import FAIL, compute_metrics, plot_confusion
from tugas4.common.labels import load_split

ROOT = Path(__file__).resolve().parents[3]          # root repo
DATASETS = {"rps": "rock-paper-scissors", "cards": "playing-cards"}


def load_model(problem: str, path: str | None):
    if problem == "rps":
        from tugas4.classic_rps.model import RPSClassic as M
    else:
        from tugas4.classic_cards.model import CardClassic as M
    return M.load(path or str(ROOT / "models" / f"classic_{problem}.joblib"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=["rps", "cards"])
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--model", default=None, help="path .joblib (default models/classic_<problem>.joblib)")
    ap.add_argument("--examples", type=int, default=6,
                    help="jumlah contoh benar & salah yang disimpan sebagai gambar (0 = nonaktif)")
    a = ap.parse_args()

    data_dir = ROOT / "data" / DATASETS[a.problem]
    names = load_class_names(str(data_dir / "data.yaml"))
    name_to_id = {n: i for i, n in enumerate(names)}
    model = load_model(a.problem, a.model)

    first = next(load_split(data_dir, a.split), None)
    if first is not None:
        model.predict(first[1], with_visuals=False)

    rows, y_true, y_pred, imgs = [], [], [], []
    for path, img, cls, _box in load_split(data_dir, a.split):
        pred = model.predict(img, with_visuals=False)    # hanya citra yang diberikan ke model
        pid = name_to_id.get(pred.label, FAIL) if pred.label is not None else FAIL
        y_true.append(cls)
        y_pred.append(pid)
        rows.append({"file": path.name, "true": names[cls],
                     "pred": pred.label if pred.label is not None else "gagal",
                     "confidence": round(float(pred.confidence), 4),
                     "correct": int(pid == cls), "time_ms": round(pred.time_ms, 2)})
        imgs.append(path)

    m = compute_metrics(y_true, y_pred, len(names))
    df = pd.DataFrame(rows)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    tag = f"{a.problem}_classic_{a.split}"
    plot_confusion(m["confusion"], names, out / f"{tag}_cm.png",
                   f"classic {a.problem} ({a.split}) acc={m['accuracy']:.3f} F1={m['macro_f1']:.3f}")
    df.to_csv(out / f"{tag}_predictions.csv", index=False)

    summary = {
        "method": "classic",
        "split": a.split,
        "n_images": len(df),
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "n_failed": int((df.pred == "gagal").sum()),
        "time_ms_mean": float(df.time_ms.mean()),
        "time_ms_median": float(df.time_ms.median()),
    }
    (out / f"{tag}.json").write_text(json.dumps(summary, indent=2))

    if a.examples > 0:
        ex_dir = out / f"{tag}_examples"
        ex_dir.mkdir(exist_ok=True)
        wrong = df.index[df.correct == 0][: a.examples]
        right = df.index[df.correct == 1][: a.examples]
        for kind, idxs in (("salah", wrong), ("benar", right)):
            for i in idxs:
                img = cv2.imread(str(imgs[i]))
                p = model.predict(img, with_visuals=True)
                tiles = [cv2.resize(v, (320, int(320 * v.shape[0] / v.shape[1]))) for v in p.visuals.values()]
                hmax = max(t.shape[0] for t in tiles)
                tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
                cv2.imwrite(str(ex_dir / f"{kind}_{rows[i]['true']}_as_{rows[i]['pred']}_{imgs[i].stem}.jpg"),
                            np.hstack(tiles))

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
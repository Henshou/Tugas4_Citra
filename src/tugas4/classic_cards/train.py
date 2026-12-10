"""Pelatihan metode klasik kartu remi.

    uv run python -m tugas4.classic_cards.train --data data/playing-cards

- TRAIN : lokalisasi + koreksi perspektif -> fitur; augmentasi (rot180 + jitter
          kecil) hanya di train. Jika lokalisasi gagal pada citra train, crop bbox
          anotasi dipakai (hanya untuk training, boleh menurut ketentuan).
- VALID : memilih klasifier & hyperparameter (tidak dipakai melatih).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from tugas4.classic_cards.features import card_features
from tugas4.classic_cards.localize import CARD_H, CARD_W, localize_card
from tugas4.classic_cards.model import CardClassic
from tugas4.common.dataset import load_class_names
from tugas4.common.labels import iou_xyxy, list_split, load_split

rng = np.random.default_rng(0)


def _report_progress(stage, current, total):
    interval = max(1, total // 10)
    if current == total or current % interval == 0:
        print(f"{stage}: {current}/{total} ({current / total:.0%})", flush=True)


def jitter(card: np.ndarray) -> np.ndarray:
    ang = rng.uniform(-3, 3)
    sc = rng.uniform(0.97, 1.03)
    tx, ty = rng.uniform(-0.03, 0.03) * CARD_W, rng.uniform(-0.03, 0.03) * CARD_H
    M = cv2.getRotationMatrix2D((CARD_W / 2, CARD_H / 2), ang, sc)
    M[:, 2] += (tx, ty)
    out = cv2.warpAffine(card, M, (CARD_W, CARD_H), borderMode=cv2.BORDER_REPLICATE)
    out = cv2.convertScaleAbs(out, alpha=rng.uniform(0.9, 1.1), beta=rng.uniform(-10, 10))
    return out


def card_from_image(img, box=None):
    loc = localize_card(img)
    if loc.found or box is None:
        return loc.warped, loc
    x1, y1, x2, y2 = box
    return cv2.resize(img[y1:y2, x1:x2], (CARD_W, CARD_H)), loc


def quad_iou(loc, box) -> float:
    q = loc.quad
    return iou_xyxy((q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()), box) if loc.found else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/playing-cards")
    ap.add_argument("--out", default="models/classic_cards.joblib")
    ap.add_argument("--jitter", type=int, default=1)
    ap.add_argument("--min-train-iou", type=float, default=0.5,
                    help="sampel train dengan IoU(lokalisasi, bbox anotasi) di bawah ini dibuang")
    ap.add_argument("--c-grid", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    args = ap.parse_args()

    root = Path(args.data)
    names = load_class_names(str(root / "data.yaml"))
    t0 = time.time()

    X, y, n_fallback = [], [], 0
    train_total = len(list_split(root, "train"))
    for i, (_, img, cls, box) in enumerate(load_split(root, "train"), 1):
        card, loc = card_from_image(img, box)
        n_fallback += (not loc.found)
        variants = [card, cv2.rotate(card, cv2.ROTATE_180)]
        for _ in range(args.jitter):
            j = jitter(card)
            variants += [j, cv2.rotate(j, cv2.ROTATE_180)]
        for v in variants:
            X.append(card_features(v)); y.append(cls)
        _report_progress("Ekstraksi fitur train", i, train_total)
    X, y = np.array(X, dtype=np.float32), np.array(y)
    print(f"train: fitur {X.shape}, lokalisasi gagal (pakai bbox): {n_fallback}, {time.time() - t0:.0f}s", flush=True)

    Xv, yv, ious = [], [], []
    valid_total = len(list_split(root, "valid"))
    for i, (_, img, cls, box) in enumerate(load_split(root, "valid"), 1):
        loc = localize_card(img)
        q = loc.quad
        pb = (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())
        ious.append(iou_xyxy(pb, box) if loc.found else 0.0)
        Xv.append(card_features(loc.warped)); yv.append(cls)
        _report_progress("Ekstraksi fitur valid", i, valid_total)
    Xv, yv, ious = np.array(Xv, dtype=np.float32), np.array(yv), np.array(ious)
    print(f"valid: lokalisasi IoU>0.7 = {(ious > 0.7).mean():.3f}, rata-rata IoU = {ious.mean():.3f}", flush=True)

    results, best = {}, (-1, None, None)
    for C in args.c_grid:
        print(f"Menguji SVM C={C} pada valid...", flush=True)
        m = OneVsRestClassifier(LinearSVC(C=C, dual=False, max_iter=1000), n_jobs=-1).fit(X, y)
        acc = float((m.predict(Xv) == yv).mean())
        results[f"svm_C={C}"] = acc
        print(f"  svm C={C}: acc valid={acc:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if acc > best[0]:
            best = (acc, m, "svm")
    for k in (1, 3):
        print(f"Menguji KNN k={k} pada valid...", flush=True)
        m = KNeighborsClassifier(k, metric="cosine", weights="distance", algorithm="brute").fit(X, y)
        acc = float((m.predict(Xv) == yv).mean())
        results[f"knn_k={k}"] = acc
        print(f"  knn k={k}: acc valid={acc:.4f}", flush=True)
        if acc > best[0]:
            best = (acc, m, "knn")

    print(f"model terpilih: {best[2]} (valid acc {best[0]:.4f})", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    CardClassic(best[1], names, best[2]).save(args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps(
        {"valid_acc": results, "chosen": best[2], "loc_iou_mean_valid": float(ious.mean()),
         "train_fallback": n_fallback}, indent=2))
    print(f"disimpan -> {args.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

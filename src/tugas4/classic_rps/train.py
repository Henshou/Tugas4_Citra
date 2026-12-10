import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.svm import LinearSVC

from tugas4.classic_rps.features import patch_features
from tugas4.classic_rps.model import (
    MAX_SIDE,
    RPSClassic,
    RPSConfig,
    _prep,
    iou_matrix,
    make_windows,
    window_features,
)
from tugas4.common.dataset import load_class_names
from tugas4.common.labels import list_split, load_split

rng = np.random.default_rng(0)
CFG = RPSConfig()


def _report_progress(stage, current, total):
    interval = max(1, total // 10)
    if current == total or current % interval == 0:
        print(f"{stage}: {current}/{total} ({current / total:.0%})", flush=True)


def _scaled(img, box):
    small, s = _prep(img, MAX_SIDE)
    b = np.array(box, dtype=np.float32) * s
    h, w = small.shape[:2]
    b = np.array([max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])], dtype=np.int32)
    return small, b


def _jitter(box, w, h, n):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    out = []
    for _ in range(n):
        sc = rng.uniform(0.9, 1.1)
        nw, nh = bw * sc, bh * sc
        cx = (x1 + x2) / 2 + rng.uniform(-0.08, 0.08) * bw
        cy = (y1 + y2) / 2 + rng.uniform(-0.08, 0.08) * bh
        b = (int(max(0, cx - nw / 2)), int(max(0, cy - nh / 2)), int(min(w, cx + nw / 2)), int(min(h, cy + nh / 2)))
        if b[2] - b[0] > 8 and b[3] - b[1] > 8:
            out.append(b)
    return out


def build_initial(train, n_cls, anchors, args):
    X, y = [], []
    for i, (small, box, cls) in enumerate(train, 1):
        h, w = small.shape[:2]
        for b in [tuple(box)] + _jitter(box, w, h, args.jitter):
            crop = small[b[1]:b[3], b[0]:b[2]]
            X.append(patch_features(crop)); y.append(cls)
            X.append(patch_features(cv2.flip(crop, 1))); y.append(cls)   # flip: aug hanya di train
        wins = make_windows(w, h, anchors, CFG.scales, CFG.stride_frac)
        ious = iou_matrix(box, wins)
        cand = wins[ious < 0.2]
        pick = cand[rng.choice(len(cand), size=min(args.neg_per_img, len(cand)), replace=False)]
        for bx in pick:
            X.append(patch_features(small[bx[1]:bx[3], bx[0]:bx[2]])); y.append(n_cls)
        _report_progress("Fitur awal", i, len(train))
    return np.array(X), np.array(y)


def mine_hard_negatives(clf, train, n_cls, anchors, args):
    X = []
    for sample_index, (small, box, _) in enumerate(train, 1):
        h, w = small.shape[:2]
        wins = make_windows(w, h, anchors, CFG.scales, CFG.stride_frac)
        sc = clf.decision_function(window_features(small, wins))[:, :n_cls].max(1)
        ious = iou_matrix(box, wins)
        neg = np.where((ious < 0.2) & (sc > -0.5))[0]
        neg = neg[np.argsort(-sc[neg])][: args.hard_per_img]
        for negative_index in neg:
            b = wins[negative_index]
            X.append(patch_features(small[b[1]:b[3], b[0]:b[2]]))
        _report_progress("Hard-negative mining", sample_index, len(train))
    return np.array(X)


def valid_accuracy(clf, anchors, names, valid_raw):
    model = RPSClassic(clf, anchors, names, RPSConfig())
    ok = sum(model.predict(img, with_visuals=False).label == names[c] for img, c in valid_raw)
    return ok / max(1, len(valid_raw))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/rock-paper-scissors")
    ap.add_argument("--out", default="models/classic_rps.joblib")
    ap.add_argument("--k-anchor", type=int, default=4)
    ap.add_argument("--jitter", type=int, default=4)
    ap.add_argument("--neg-per-img", type=int, default=15)
    ap.add_argument("--hard-per-img", type=int, default=10)
    ap.add_argument("--mining-rounds", type=int, default=1)
    ap.add_argument("--c-grid", type=float, nargs="+", default=[0.003, 0.01, 0.03, 0.1])
    args = ap.parse_args()

    root = Path(args.data)
    names = load_class_names(str(root / "data.yaml"))
    n_cls = len(names)
    t0 = time.time()

    train = []
    train_total = len(list_split(root, "train"))
    for i, (_, img, cls, box) in enumerate(load_split(root, "train"), 1):
        small, b = _scaled(img, box)
        train.append((small, b, cls))
        _report_progress("Memuat train", i, train_total)
    print(f"train: {len(train)} citra, kelas={names}", flush=True)

    wh = np.array([[b[2] - b[0], b[3] - b[1]] for _, b, _ in train], dtype=np.float32)
    anchors = KMeans(args.k_anchor, n_init=10, random_state=0).fit(wh).cluster_centers_
    print("anchor (w,h) px @", MAX_SIDE, ":", anchors.round(0).tolist(), flush=True)

    X, y = build_initial(train, n_cls, anchors, args)
    print(f"fitur awal: {X.shape}, {time.time() - t0:.0f}s", flush=True)

    def fit(C):
        return LinearSVC(C=C, dual=False, class_weight="balanced", max_iter=5000).fit(X, y)

    print("Melatih classifier awal...", flush=True)
    clf = fit(0.01)
    for r in range(args.mining_rounds):
        Xh = mine_hard_negatives(clf, train, n_cls, anchors, args)
        if len(Xh) == 0:
            break
        X = np.vstack([X, Xh]); y = np.concatenate([y, np.full(len(Xh), n_cls)])
        clf = fit(0.01)
        print(f"mining ronde {r + 1}: +{len(Xh)} hard negative, {time.time() - t0:.0f}s", flush=True)

    valid_raw = []
    valid_total = len(list_split(root, "valid"))
    for i, (_, img, c, _) in enumerate(load_split(root, "valid"), 1):
        valid_raw.append((img, c))
        _report_progress("Memuat valid", i, valid_total)
    scores = {}
    for C in args.c_grid:
        print(f"Menguji C={C} pada valid...", flush=True)
        scores[C] = valid_accuracy(fit(C), anchors, names, valid_raw)
        print(f"  C={C}: acc valid={scores[C]:.4f}", flush=True)
    bestC = max(scores, key=scores.get)
    clf = fit(bestC)
    print(f"C terbaik={bestC} (valid acc {scores[bestC]:.4f})", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    RPSClassic(clf, anchors, names, RPSConfig()).save(args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps(
        {"best_C": bestC, "valid_acc": scores, "anchors": anchors.tolist(), "class_names": names,
         "n_train_features": int(len(X))}, indent=2))
    print(f"disimpan -> {args.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

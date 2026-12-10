"""Pelatihan metode klasik RPS.

    uv run python -m tugas4.classic_rps.train --data data/rock-paper-scissors

- TRAIN  : positif (crop bbox + jitter + flip) dan negatif (window latar) +
           hard-negative mining -> melatih LinearSVC.
- VALID  : hanya untuk memilih C (tidak dipakai melatih/mining).
- TEST   : tidak disentuh di sini (lihat tugas4.classic_eval).
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import KernelDensity
from sklearn.svm import LinearSVC

from tugas4.common.dataset import load_class_names
from tugas4.common.labels import load_split
from tugas4.classic_rps.features import patch_features
from tugas4.classic_rps.model import (MAX_SIDE, RPSClassic, RPSConfig, _prep, iou_matrix,
                                      make_windows, window_features)

rng = np.random.default_rng(0)
CFG = RPSConfig()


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
    for small, box, cls in train:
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
    return np.array(X), np.array(y)


def mine_hard_negatives(clf, train, n_cls, anchors, args):
    X = []
    for small, box, _ in train:
        h, w = small.shape[:2]
        wins = make_windows(w, h, anchors, CFG.scales, CFG.stride_frac)
        sc = clf.decision_function(window_features(small, wins))[:, :n_cls].max(1)
        ious = iou_matrix(box, wins)
        neg = np.where((ious < 0.2) & (sc > -0.5))[0]
        neg = neg[np.argsort(-sc[neg])][: args.hard_per_img]
        for i in neg:
            b = wins[i]
            X.append(patch_features(small[b[1]:b[3], b[0]:b[2]]))
    return np.array(X)


def fit_position_prior(train, bw=0.07):
    c = np.array([[(b[0] + b[2]) / 2 / sm.shape[1], (b[1] + b[3]) / 2 / sm.shape[0]] for sm, b, _ in train])
    kde = KernelDensity(bandwidth=bw).fit(c)
    return kde, float(kde.score_samples(c).max())


def select_on_valid(clf, anchors, names, kde, kde_ref, valid_raw, lp_grid, lf_grid):
    model = RPSClassic(clf, anchors, names, RPSConfig(), kde, kde_ref)
    cache = [(model.scan(img), c) for img, c in valid_raw]
    res = {}
    for lp, lf in itertools.product(lp_grid, lf_grid):
        ok = 0
        for (small, _s, wins, scores, faces), c in cache:
            cls, *_ = model.decide(wins, scores, small.shape[:2], faces, lp, lf)
            ok += cls == c
        res[(lp, lf)] = ok / len(cache)
    return res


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
    ap.add_argument("--lam-prior-grid", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.4])
    ap.add_argument("--lam-face-grid", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    args = ap.parse_args()

    root = Path(args.data)
    names = load_class_names(str(root / "data.yaml"))
    n_cls = len(names)
    t0 = time.time()

    train = []
    for _, img, cls, box in load_split(root, "train"):
        small, b = _scaled(img, box)
        train.append((small, b, cls))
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

    kde, kde_ref = fit_position_prior(train)
    valid_raw = [(img, c) for _, img, c, _ in load_split(root, "valid")]
    table, best = {}, (-1.0, None, None, None)
    for C in args.c_grid:
        res = select_on_valid(fit(C), anchors, names, kde, kde_ref, valid_raw,
                              args.lam_prior_grid, args.lam_face_grid)
        base = res[(0.0, 0.0)] if (0.0, 0.0) in res else float("nan")
        (lp, lf), acc = max(res.items(), key=lambda kv: kv[1])
        table[C] = {"acc_tanpa_prior_wajah": base, "best_lam_prior": lp, "best_lam_face": lf, "acc": acc}
        print(f"  C={C}: tanpa prior/wajah={base:.4f} -> terbaik {acc:.4f} (lam_prior={lp}, lam_face={lf})")
        if acc > best[0]:
            best = (acc, C, lp, lf)
    acc, bestC, lp, lf = best
    clf = fit(bestC)
    print(f"terpilih: C={bestC}, lam_prior={lp}, lam_face={lf} (valid acc {acc:.4f})", flush=True)
    cfg = RPSConfig(lam_prior=lp, lam_face=lf)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    RPSClassic(clf, anchors, names, cfg, kde, kde_ref).save(args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps(
        {"best_C": bestC, "lam_prior": lp, "lam_face": lf, "valid_acc": table, "anchors": anchors.tolist(), "class_names": names,
         "n_train_features": len(X)}, indent=2))
    print(f"disimpan -> {args.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

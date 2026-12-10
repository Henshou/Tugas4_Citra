import argparse
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import KernelDensity
from sklearn.svm import SVC, LinearSVC

from tugas4.classic_rps.features import patch_features
from tugas4.classic_rps.model import (
    MAX_SIDE,
    RPSClassic,
    RPSConfig,
    _prep,
    detect_faces,
    iou_matrix,
    largest_face,
    make_windows,
    rel_features,
    window_features,
)
from tugas4.common.dataset import load_class_names
from tugas4.common.labels import load_split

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
    c = np.array([[(b[0] + b[2]) / 2 / sm.shape[1], (b[1] + b[3]) / 2 / sm.shape[0]] for sm, b, _, _ in train])
    kde = KernelDensity(bandwidth=bw).fit(c)
    return kde, float(kde.score_samples(c).max())


def fit_relative_prior(train, bw=0.4):
    pts = []
    for _sm, b, _c, faces in train:
        f = largest_face(faces)
        if f is not None:
            pts.append(rel_features(np.array([b]), f)[0])
    if len(pts) < 20:
        return None, 0.0, len(pts)
    pts = np.array(pts)
    kde = KernelDensity(bandwidth=bw).fit(pts)
    return kde, float(kde.score_samples(pts).max()), len(pts)


def loc_stats(model, cache, lp, lf, lr, bw=0.0, mh=0.0):
    ious = []
    for (small, s, wins, scores, faces, parts), gt in cache:
        _c, _p, best, _ws = model.decide(wins, scores, small.shape[:2], faces, lp, lf, lr, bw, mh, parts)
        ious.append(iou_matrix(wins[best], np.array([gt]))[0])
    ious = np.array(ious)
    return float((ious >= 0.5).mean()), float(ious.mean())


def final_accuracy(model, cache, valid_labels):
    ok, ious = 0, []
    for ((small, s, wins, scores, faces, parts), gt), c in zip(cache, valid_labels):
        cls, _p, best, _ws = model.decide(wins, scores, small.shape[:2], faces, parts=parts)
        sbox = wins[best]
        if model.cfg.refine:
            cls, _conf, sbox = model.refine_and_classify(small, sbox, faces)
        ok += cls == c
        ious.append(iou_matrix(np.asarray(sbox), np.array([gt]))[0])
    return ok / len(cache), float((np.array(ious) >= 0.5).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/rock-paper-scissors")
    ap.add_argument("--out", default="models/classic_rps.joblib")
    ap.add_argument("--k-anchor", type=int, default=4)
    ap.add_argument("--jitter", type=int, default=4)
    ap.add_argument("--neg-per-img", type=int, default=25)
    ap.add_argument("--hard-per-img", type=int, default=25)
    ap.add_argument("--mining-rounds", type=int, default=2)
    ap.add_argument("--c-grid", type=float, nargs="+", default=[0.01, 0.03])
    ap.add_argument("--cls-c-grid", type=float, nargs="+", default=[1.0, 3.0, 10.0, 30.0])
    ap.add_argument("--lam-prior-grid", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    ap.add_argument("--lam-face-grid", type=float, nargs="+", default=[0.0, 1.0, 2.0])
    ap.add_argument("--lam-rel-grid", type=float, nargs="+", default=[0.0, 0.2, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--bg-weight-grid", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--min-hog-grid", type=float, nargs="+", default=[0.0, 1.5, 2.5, 3.5])
    args = ap.parse_args()

    root = Path(args.data)
    names = load_class_names(str(root / "data.yaml"))
    n_cls = len(names)
    t0 = time.time()

    train = []
    for _, img, cls, box in load_split(root, "train"):
        small, b = _scaled(img, box)
        train.append((small, b, cls, detect_faces(small)))
    print(f"train: {len(train)} citra, kelas={names}, wajah terdeteksi: "
          f"{sum(len(t[3]) > 0 for t in train)}/{len(train)}")

    wh = np.array([[b[2] - b[0], b[3] - b[1]] for _, b, _, _ in train], dtype=np.float32)
    anchors = KMeans(args.k_anchor, n_init=10, random_state=0).fit(wh).cluster_centers_
    print("anchor (w,h) px @", MAX_SIDE, ":", anchors.round(0).tolist())

    tr3 = [(sm, b, c) for sm, b, c, _ in train]
    X, y = build_initial(tr3, n_cls, anchors, args)
    print(f"fitur awal: {X.shape}, {time.time() - t0:.0f}s")

    def fit(C):
        return LinearSVC(C=C, dual=False, class_weight="balanced", max_iter=5000).fit(X, y)

    clf = fit(0.01)
    for r in range(args.mining_rounds):
        Xh = mine_hard_negatives(clf, tr3, n_cls, anchors, args)
        if len(Xh) == 0:
            break
        X = np.vstack([X, Xh]); y = np.concatenate([y, np.full(len(Xh), n_cls)])
        clf = fit(0.01)
        print(f"mining ronde {r + 1}: +{len(Xh)} hard negative, {time.time() - t0:.0f}s")

    kde, kde_ref = fit_position_prior(train)
    kde_rel, kde_rel_ref, n_rel = fit_relative_prior(train)
    print(f"prior relatif-wajah: {n_rel} titik latih ({'aktif' if kde_rel is not None else 'nonaktif'})")

    pos = y < n_cls
    valid_items = list(load_split(root, "valid"))
    Xv_gt, yv = [], []
    for _, img, c, box in valid_items:
        small, b = _scaled(img, box)
        Xv_gt.append(patch_features(small[b[1]:b[3], b[0]:b[2]])); yv.append(c)
    Xv_gt, yv = np.array(Xv_gt), np.array(yv)
    best_cls = (-1.0, None, None)
    for Cc in args.cls_c_grid:
        m = SVC(C=Cc, kernel="rbf", gamma="scale", class_weight="balanced").fit(X[pos], y[pos])
        acc = float((m.predict(Xv_gt) == yv).mean())
        print(f"  klasifier gestur SVC-RBF C={Cc}: akurasi crop-GT valid={acc:.4f}")
        if acc > best_cls[0]:
            best_cls = (acc, Cc, m)
    cls_model = best_cls[2]
    print(f"klasifier gestur terpilih C={best_cls[1]} (crop-GT valid {best_cls[0]:.4f}); "
          f"pembanding LinearSVC 4-kelas: "
          f"{float((clf.decision_function(Xv_gt)[:, :n_cls].argmax(1) == yv).mean()):.4f}")

    table, best = {}, (-1.0, None, None)
    for C in args.c_grid:
        det = fit(C)
        model = RPSClassic(det, anchors, names, RPSConfig(), kde, kde_ref, kde_rel, kde_rel_ref, cls_model)
        cache = []
        for _, img, c, box in valid_items:
            small, s, wins, scores, faces = model.scan(img)
            parts = model.adjust_parts(wins, small.shape[:2], faces)
            cache.append(((small, s, wins, scores, faces, parts), np.array(box) * s))
        grid = {k: loc_stats(model, cache, *k) for k in itertools.product(
            args.lam_prior_grid, args.lam_face_grid, args.lam_rel_grid, args.bg_weight_grid, args.min_hog_grid)}
        base = grid[(0.0, 0.0, 0.0, 0.0, 0.0)] if (0.0,) * 5 in grid else (float("nan"),) * 2
        (lp, lf, lr, bw, mh), (loc, miou) = max(grid.items(), key=lambda kv: kv[1])
        res_ref = {}
        for refine in (True, False):
            model.cfg = RPSConfig(lam_prior=lp, lam_face=lf, lam_rel=lr, bg_weight=bw, min_hog=mh, refine=refine)
            res_ref[refine] = final_accuracy(model, cache, yv)
        refine = max(res_ref, key=lambda r: res_ref[r])
        acc, loc_ref = res_ref[refine]
        model.cfg = RPSConfig(lam_prior=lp, lam_face=lf, lam_rel=lr, bg_weight=bw, min_hog=mh, refine=refine)
        table[C] = {"loc_iou50_tanpa_prior": base[0], "loc_iou50_dengan_prior": loc, "lam_prior": lp,
                    "lam_face": lf, "lam_rel": lr, "bg_weight": bw, "min_hog": mh, "refine": refine, "acc_valid_final": acc,
                    "loc_iou50_final": loc_ref,
                    "acc_tanpa_refine": res_ref[False][0], "acc_dengan_refine": res_ref[True][0]}
        print(f"  C={C}: lokalisasi kasar IoU>=0.5 {base[0]:.3f} -> {loc:.3f} (lam_prior={lp}, lam_face={lf}, lam_rel={lr}, bg_weight={bw}, min_hog={mh});"
              f" acc tanpa refine={res_ref[False][0]:.4f}, dengan refine={res_ref[True][0]:.4f}"
              f" -> refine={refine}; AKURASI valid akhir={acc:.4f} (lokalisasi {loc_ref:.3f})")
        if acc > best[0]:
            best = (acc, C, model.cfg)
    acc, bestC, cfg = best
    print(f"terpilih: C={bestC}, {cfg} (valid acc {acc:.4f})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    RPSClassic(fit(bestC), anchors, names, cfg, kde, kde_ref, kde_rel, kde_rel_ref, cls_model).save(args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps(
        {"best_C": bestC, "cfg": cfg.__dict__ | {"scales": list(cfg.scales)}, "valid": table,
         "cls_C": best_cls[1], "cls_crop_gt_valid_acc": best_cls[0],
         "anchors": anchors.tolist(), "class_names": names, "n_rel_prior_points": n_rel}, indent=2))
    print(f"disimpan -> {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

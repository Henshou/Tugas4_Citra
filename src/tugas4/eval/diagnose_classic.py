"""Diagnosis metode klasik (hanya pada VALID):
    uv run python -m tugas4.eval.diagnose_classic cards
    uv run python -m tugas4.eval.diagnose_classic rps
Memisahkan kesalahan lokalisasi vs klasifikasi dan menyimpan overlay kasus terburuk
ke results/debug_<problem>/.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from tugas4.common.dataset import load_class_names
from tugas4.common.labels import iou_xyxy, load_split

ROOT = Path(__file__).resolve().parents[3]
DATASETS = {"rps": "rock-paper-scissors", "cards": "playing-cards"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=["rps", "cards"])
    ap.add_argument("--n-debug", type=int, default=24)
    a = ap.parse_args()

    data = ROOT / "data" / DATASETS[a.problem]
    names = load_class_names(str(data / "data.yaml"))
    out = ROOT / "results" / f"debug_{a.problem}"
    out.mkdir(parents=True, exist_ok=True)

    if a.problem == "rps":
        from tugas4.classic_rps.model import RPSClassic as M
        from tugas4.classic_rps.features import patch_features
    else:
        from tugas4.classic_cards.model import CardClassic as M
    model = M.load(str(ROOT / "models" / f"classic_{a.problem}.joblib"))

    rec = []   # (iou, correct, path, img, gt_box, pred_box, pred_label, true_label)
    crop_ok = []
    for path, img, cls, gt in load_split(data, "valid"):
        p = model.predict(img, with_visuals=False)
        pb = p.boxes[0]
        rec.append((iou_xyxy(pb, gt), p.label == names[cls], path, img, gt, pb, p.label, names[cls]))
        if a.problem == "rps":   # batas atas: klasifikasi crop ground-truth langsung
            crop = img[gt[1]:gt[3], gt[0]:gt[2]]
            sc = model.classify_features(patch_features(crop)[None])[0]
            crop_ok.append(int(sc.argmax()) == cls)

    iou = np.array([r[0] for r in rec]); ok = np.array([r[1] for r in rec])
    print(f"n={len(rec)}  akurasi total={ok.mean():.3f}  IoU box rata-rata={iou.mean():.3f}")
    for t in (0.5, 0.7, 0.9):
        m = iou >= t
        if m.any():
            print(f"IoU>={t}: {m.mean():.1%} citra, akurasi pada subset ini={ok[m].mean():.3f}"
                  f" | IoU<{t}: akurasi={ok[~m].mean() if (~m).any() else float('nan'):.3f}")
    if crop_ok:
        print(f"[RPS] akurasi klasifikasi pada crop ground-truth (tanpa lokalisasi): {np.mean(crop_ok):.3f}")

    # simpan kasus terburuk (IoU terendah) dan salah-klasifikasi
    order = np.argsort(iou)[: a.n_debug]
    for k in order:
        _, good, path, img, gt, pb, pl, tl = rec[k]
        v = img.copy()
        cv2.rectangle(v, gt[:2], gt[2:], (0, 255, 0), 3)          # hijau = ground truth
        cv2.rectangle(v, tuple(map(int, pb[:2])), tuple(map(int, pb[2:])), (0, 0, 255), 3)  # merah = prediksi
        cv2.putText(v, f"true={tl} pred={pl} IoU={rec[k][0]:.2f}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"iou{rec[k][0]:.2f}_{path.stem}.jpg"), v)
    print("overlay kasus terburuk ->", out)


if __name__ == "__main__":
    main()
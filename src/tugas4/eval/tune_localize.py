"""Setel parameter lokalisasi kartu pada VALID (bukan test):

    uv run python -m tugas4.eval.tune_localize --n 400

Mencetak rata-rata IoU & persen IoU>0.7 untuk tiap kombinasi (SMOOTH_STDS, PAPER_EXP).
Salin kombinasi terbaik ke konstanta di classic_cards/localize.py, lalu latih ulang kartu.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np

from tugas4.classic_cards import localize as L
from tugas4.common.labels import iou_xyxy, load_split

ROOT = Path(__file__).resolve().parents[3]

STD_SETS = [(2.0, 3.0, 4.5, 6.5), (1.5, 2.5, 4.0, 6.0), (3.0, 5.0, 8.0, 12.0), (2.0, 4.0, 8.0), (1.0, 2.0, 3.0)]
PAPER_EXPS = [0.5, 1.0, 1.5, 2.5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400, help="jumlah citra valid yang dipakai (acak, seed tetap)")
    a = ap.parse_args()

    data = list(load_split(ROOT / "data" / "playing-cards", "valid"))
    idx = np.random.default_rng(0).permutation(len(data))[: a.n]
    data = [data[i] for i in idx]

    rows = []
    for stds, pe in itertools.product(STD_SETS, PAPER_EXPS):
        L.SMOOTH_STDS, L.PAPER_EXP = stds, pe
        ious = []
        for _, img, _c, gt in data:
            loc = L.localize_card(img)
            q = loc.quad
            ious.append(iou_xyxy((q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()), gt) if loc.found else 0.0)
        ious = np.array(ious)
        rows.append((float((ious > 0.7).mean()), float(ious.mean()), stds, pe))
        print(f"SMOOTH_STDS={stds} PAPER_EXP={pe}: IoU>0.7={rows[-1][0]:.3f}  mean IoU={rows[-1][1]:.3f}", flush=True)
    best = max(rows)
    print(f"\nTERBAIK: SMOOTH_STDS={best[2]}  PAPER_EXP={best[3]}  (IoU>0.7={best[0]:.3f}, mean={best[1]:.3f})")


if __name__ == "__main__":
    main()

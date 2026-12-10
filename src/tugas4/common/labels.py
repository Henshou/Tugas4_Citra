from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png"}


def list_split(root: str | Path, split: str) -> list[tuple[Path, Path]]:
    root = Path(root)
    pairs = []
    for img in sorted((root / split / "images").iterdir()):
        if img.suffix.lower() in IMG_EXT:
            pairs.append((img, root / split / "labels" / (img.stem + ".txt")))
    return pairs


def read_label(label_path: Path, img_w: int, img_h: int) -> tuple[int, tuple[int, int, int, int]]:
    parts = label_path.read_text().strip().splitlines()[0].split()
    cls = int(float(parts[0]))
    v = np.array(parts[1:], dtype=np.float64)
    if len(v) == 4:
        cx, cy, w, h = v
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    else:
        xs, ys = v[0::2], v[1::2]
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    box = (
        round(max(0.0, x1) * img_w),
        round(max(0.0, y1) * img_h),
        round(min(1.0, x2) * img_w),
        round(min(1.0, y2) * img_h),
    )
    return cls, box


def load_split(root: str | Path, split: str):
    for img_p, lab_p in list_split(root, split):
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        cls, box = read_label(lab_p, img.shape[1], img.shape[0])
        yield img_p, img, cls, box


def iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import joblib
import numpy as np

from tugas4.common.types import Prediction
from tugas4.classic_rps.features import hog_image, patch_features, skin_mask

MAX_SIDE = 320


@dataclass
class RPSConfig:
    max_side: int = MAX_SIDE
    scales: tuple = (0.85, 1.15)
    stride_frac: float = 0.35        # langkah window = 35% dimensi window
    vote_iou: float = 0.4
    vote_topk: int = 10


def _prep(img: np.ndarray, max_side: int):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (3, 3), 0), s


def make_windows(w: int, h: int, anchors: np.ndarray, scales, stride_frac: float) -> np.ndarray:
    out = []
    for aw, ah in anchors:
        for sc in scales:
            ww, wh = int(round(aw * sc)), int(round(ah * sc))
            if ww < 24 or wh < 24 or ww > w or wh > h:
                continue
            sx, sy = max(4, int(ww * stride_frac)), max(4, int(wh * stride_frac))
            xs = list(range(0, w - ww + 1, sx))
            ys = list(range(0, h - wh + 1, sy))
            if xs[-1] != w - ww:
                xs.append(w - ww)
            if ys[-1] != h - wh:
                ys.append(h - wh)
            for y in ys:
                for x in xs:
                    out.append((x, y, x + ww, y + wh))
    return np.array(out, dtype=np.int32).reshape(-1, 4)


def iou_matrix(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(box[0], boxes[:, 0]); iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2]); iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (a + b - inter + 1e-9)


def window_features(img: np.ndarray, wins: np.ndarray) -> np.ndarray:
    return np.stack([patch_features(img[y1:y2, x1:x2]) for x1, y1, x2, y2 in wins])


@dataclass
class RPSClassic:
    clf: object
    anchors: np.ndarray
    class_names: list
    cfg: RPSConfig = field(default_factory=RPSConfig)

    @property
    def n_cls(self) -> int:
        return len(self.class_names)

    def scan(self, img: np.ndarray):
        small, s = _prep(img, self.cfg.max_side)
        h, w = small.shape[:2]
        wins = make_windows(w, h, self.anchors, self.cfg.scales, self.cfg.stride_frac)
        if len(wins) == 0:
            wins = np.array([[0, 0, w, h]], dtype=np.int32)
        scores = self.clf.decision_function(window_features(small, wins))
        return small, s, wins, scores

    def predict(self, img_bgr: np.ndarray, with_visuals: bool = True) -> Prediction:
        t0 = time.perf_counter()
        small, s, wins, scores = self.scan(img_bgr)
        fg = scores[:, : self.n_cls]
        win_score = fg.max(axis=1)
        best = int(win_score.argmax())
        iou = iou_matrix(wins[best], wins)
        idx = np.where(iou >= self.cfg.vote_iou)[0]
        idx = idx[np.argsort(-win_score[idx])][: self.cfg.vote_topk]
        mean_fg = fg[idx].mean(axis=0)
        cls = int(mean_fg.argmax())
        e = np.exp(mean_fg - mean_fg.max())
        conf = float(e[cls] / e.sum())
        box = (wins[best] / s).astype(int)
        h0, w0 = img_bgr.shape[:2]
        box = (int(max(0, box[0])), int(max(0, box[1])), int(min(w0, box[2])), int(min(h0, box[3])))
        time_ms = (time.perf_counter() - t0) * 1000

        pred = Prediction(label=self.class_names[cls], confidence=conf, boxes=[box], time_ms=time_ms)
        if with_visuals:
            pred.visuals = self._visuals(img_bgr, box, wins, win_score, small.shape[:2], s, pred.label, conf)
        return pred

    def _visuals(self, img, box, wins, win_score, small_hw, s, label, conf):
        x1, y1, x2, y2 = box
        roi = img[y1:y2, x1:x2]
        boxed = img.copy()
        cv2.rectangle(boxed, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(boxed, f"{label} {conf:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        hm = np.full(small_hw, win_score.min(), dtype=np.float32)
        for (a, b, c, d), sc in zip(wins, win_score):
            hm[b:d, a:c] = np.maximum(hm[b:d, a:c], sc)
        hm = cv2.normalize(hm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        hm = cv2.resize(cv2.applyColorMap(hm, cv2.COLORMAP_JET), (img.shape[1], img.shape[0]))
        heat = cv2.addWeighted(img, 0.5, hm, 0.5, 0)
        mask = cv2.cvtColor(skin_mask(roi), cv2.COLOR_GRAY2BGR) if roi.size else roi
        return {
            "1. Hasil deteksi + label": boxed,
            "2. Peta skor window": heat,
            "3. ROI gestur": roi,
            "4. Segmentasi kulit (YCrCb)": mask,
            "5. Visualisasi HOG": hog_image(roi) if roi.size else roi,
        }

    def save(self, path: str):
        joblib.dump({"clf": self.clf, "anchors": self.anchors,
                     "class_names": self.class_names, "cfg": self.cfg}, path, compress=3)

    @classmethod
    def load(cls, path: str) -> "RPSClassic":
        d = joblib.load(path)
        return cls(d["clf"], d["anchors"], d["class_names"], d["cfg"])

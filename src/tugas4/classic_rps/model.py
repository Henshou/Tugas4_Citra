"""Pengenal gestur batu/gunting/kertas — metode klasik.

Pipeline (hanya citra sebagai masukan):
 1. Normalisasi ukuran (sisi terpanjang = MAX_SIDE) + Gaussian blur ringan.
 2. Sliding window multi-skala. Bentuk window (anchor) didapat dari K-Means
    terhadap ukuran bbox pada TRAIN set -> posisi tangan tidak perlu diketahui.
 3. Tiap window: HOG + histogram warna CrCb -> LinearSVC 4 kelas
    (rock, paper, scissors, latar).
 4. Window dengan skor gestur tertinggi dipilih; kelas diputuskan dengan voting
    skor window-window yang tumpang tindih (IoU) dengannya.
"""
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
    lam_prior: float = 0.0           # bobot prior posisi tangan (dipelajari dari bbox train)
    lam_face: float = 0.0            # bobot penalti window yang menutupi wajah (Viola-Jones)
    prior_clip: float = -6.0         # batas bawah log-prior ternormalisasi
    face_overlap_full: float = 0.5   # overlap (thd. luas window) yang dihukum penuh


_CASCADE = None


def _face_cascade():
    """Viola-Jones (Haar cascade wajah frontal bawaan OpenCV). None bila berkas tidak ada."""
    global _CASCADE
    if _CASCADE is None:
        p = getattr(cv2, "data", None)
        path = (p.haarcascades if p else "") + "haarcascade_frontalface_default.xml"
        c = cv2.CascadeClassifier(path)
        _CASCADE = c if not c.empty() else False
    return _CASCADE or None


def detect_faces(small_bgr: np.ndarray) -> np.ndarray:
    """Kotak wajah (x1,y1,x2,y2) pada citra kerja. Wajah bukan gestur -> dipakai menekan window."""
    c = _face_cascade()
    if c is None:
        return np.zeros((0, 4), np.int32)
    g = cv2.equalizeHist(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY))
    f = c.detectMultiScale(g, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    return np.array([[x, y, x + w, y + h] for x, y, w, h in f], np.int32).reshape(-1, 4)


def _prep(img: np.ndarray, max_side: int):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (3, 3), 0), s


def make_windows(w: int, h: int, anchors: np.ndarray, scales, stride_frac: float) -> np.ndarray:
    """Semua window (x1,y1,x2,y2) yang muat di citra (w,h)."""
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
    kde: object = None               # KernelDensity atas pusat bbox train (normalisasi 0..1)
    kde_ref: float = 0.0             # log-densitas maksimum pada data train (normalisasi prior)

    @property
    def n_cls(self) -> int:
        return len(self.class_names)

    # ---------------------------------------------------------------- scan
    def scan(self, img: np.ndarray):
        """Skor mentah seluruh window. Return (small, scale, wins, scores[n_win, n_cls+1], faces)."""
        small, s = _prep(img, self.cfg.max_side)
        h, w = small.shape[:2]
        wins = make_windows(w, h, self.anchors, self.cfg.scales, self.cfg.stride_frac)
        if len(wins) == 0:
            wins = np.array([[0, 0, w, h]], dtype=np.int32)
        scores = self.clf.decision_function(window_features(small, wins))
        return small, s, wins, scores, detect_faces(small)

    def window_adjust(self, wins, hw, faces, lam_prior=None, lam_face=None) -> np.ndarray:
        """Koreksi skor tiap window: + prior posisi (<=0) - penalti overlap wajah."""
        lp = self.cfg.lam_prior if lam_prior is None else lam_prior
        lf = self.cfg.lam_face if lam_face is None else lam_face
        adj = np.zeros(len(wins), np.float32)
        h, w = hw
        if lp and self.kde is not None:
            c = np.c_[(wins[:, 0] + wins[:, 2]) / 2 / w, (wins[:, 1] + wins[:, 3]) / 2 / h]
            logp = np.maximum(self.kde.score_samples(c) - self.kde_ref, self.cfg.prior_clip)
            adj += lp * logp
        if lf and len(faces):
            area = (wins[:, 2] - wins[:, 0]) * (wins[:, 3] - wins[:, 1])
            for f in faces:
                ix = np.clip(np.minimum(wins[:, 2], f[2]) - np.maximum(wins[:, 0], f[0]), 0, None)
                iy = np.clip(np.minimum(wins[:, 3], f[3]) - np.maximum(wins[:, 1], f[1]), 0, None)
                frac = ix * iy / area
                adj -= lf * np.minimum(1.0, frac / self.cfg.face_overlap_full)
        return adj

    def decide(self, wins, scores, hw, faces, lam_prior=None, lam_face=None):
        """Pilih window terbaik + voting kelas. Return (cls, conf, best_idx, win_score)."""
        fg = scores[:, : self.n_cls]
        win_score = fg.max(axis=1) + self.window_adjust(wins, hw, faces, lam_prior, lam_face)
        best = int(win_score.argmax())
        iou = iou_matrix(wins[best], wins)
        idx = np.where(iou >= self.cfg.vote_iou)[0]
        idx = idx[np.argsort(-win_score[idx])][: self.cfg.vote_topk]
        mean_fg = fg[idx].mean(axis=0)
        cls = int(mean_fg.argmax())
        e = np.exp(mean_fg - mean_fg.max())
        return cls, float(e[cls] / e.sum()), best, win_score

    # ------------------------------------------------------------- predict
    def predict(self, img_bgr: np.ndarray, with_visuals: bool = True) -> Prediction:
        t0 = time.perf_counter()
        small, s, wins, scores, faces = self.scan(img_bgr)
        cls, conf, best, win_score = self.decide(wins, scores, small.shape[:2], faces)
        box = (wins[best] / s).astype(int)
        h0, w0 = img_bgr.shape[:2]
        box = (int(max(0, box[0])), int(max(0, box[1])), int(min(w0, box[2])), int(min(h0, box[3])))
        time_ms = (time.perf_counter() - t0) * 1000

        pred = Prediction(label=self.class_names[cls], confidence=conf, boxes=[box], time_ms=time_ms)
        if with_visuals:
            pred.visuals = self._visuals(img_bgr, box, wins, win_score, small.shape[:2], s,
                                         pred.label, conf, faces)
        return pred

    # ------------------------------------------------------------- visuals
    def _visuals(self, img, box, wins, win_score, small_hw, s, label, conf, faces=()):
        x1, y1, x2, y2 = box
        roi = img[y1:y2, x1:x2]
        boxed = img.copy()
        cv2.rectangle(boxed, (x1, y1), (x2, y2), (0, 200, 0), 2)
        for f in faces:                                     # biru = wajah (Viola-Jones, ditekan)
            fx1, fy1, fx2, fy2 = (np.array(f) / s).astype(int)
            cv2.rectangle(boxed, (fx1, fy1), (fx2, fy2), (255, 128, 0), 2)
        cv2.putText(boxed, f"{label} {conf:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        # peta panas skor window (max skor per piksel)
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

    # ----------------------------------------------------------- simpan/muat
    def save(self, path: str):
        joblib.dump({"clf": self.clf, "anchors": self.anchors,
                     "class_names": self.class_names, "cfg": self.cfg,
                     "kde": self.kde, "kde_ref": self.kde_ref}, path, compress=3)

    @classmethod
    def load(cls, path: str) -> "RPSClassic":
        d = joblib.load(path)
        return cls(d["clf"], d["anchors"], d["class_names"], d["cfg"], d.get("kde"), d.get("kde_ref", 0.0))

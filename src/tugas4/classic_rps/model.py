from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import joblib
import numpy as np

from tugas4.classic_rps.features import HOG_DIM, hog_image, patch_features, skin_mask
from tugas4.common.types import Prediction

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
    lam_rel: float = 0.0             # bobot prior posisi/ukuran tangan relatif terhadap wajah
    bg_weight: float = 0.0           # skor window = max skor gestur - bg_weight * skor latar
    min_hog: float = 0.0             # window dgn energi gradien (norm HOG) < ini dianggap datar -> dibuang
    refine: bool = True              # pencarian halus di sekitar window kasar terbaik
    refine_top: int = 5              # jumlah window hasil penghalusan yang dirata-rata untuk klasifikasi
    prior_clip: float = -6.0         # batas bawah log-prior ternormalisasi
    face_overlap_full: float = 0.5   # overlap (thd. luas window) yang dihukum penuh


_CASCADE = None


def _face_cascade():
    global _CASCADE
    if _CASCADE is None:
        p = getattr(cv2, "data", None)
        path = (p.haarcascades if p else "") + "haarcascade_frontalface_default.xml"
        c = cv2.CascadeClassifier(path)
        _CASCADE = c if not c.empty() else False
    return _CASCADE or None


def detect_faces(small_bgr: np.ndarray) -> np.ndarray:
    c = _face_cascade()
    if c is None:
        return np.zeros((0, 4), np.int32)
    g = cv2.equalizeHist(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY))
    f = c.detectMultiScale(g, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    return np.array([[x, y, x + w, y + h] for x, y, w, h in f], np.int32).reshape(-1, 4)


def largest_face(faces: np.ndarray):
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))


def rel_features(wins: np.ndarray, face) -> np.ndarray:
    fw = max(float(face[2] - face[0]), 1.0)
    fx, fy = (face[0] + face[2]) / 2, (face[1] + face[3]) / 2
    cx, cy = (wins[:, 0] + wins[:, 2]) / 2, (wins[:, 1] + wins[:, 3]) / 2
    ww = np.maximum(wins[:, 2] - wins[:, 0], 1)
    wh = np.maximum(wins[:, 3] - wins[:, 1], 1)
    return np.c_[(cx - fx) / fw, (cy - fy) / fw, np.log(ww / fw), np.log(wh / fw)]


def _prep(img: np.ndarray, max_side: int):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (3, 3), 0), s


def make_windows(w: int, h: int, anchors: np.ndarray, scales, stride_frac: float) -> np.ndarray:
    out = []
    for aw, ah in anchors:
        for sc in scales:
            ww, wh = round(aw * sc), round(ah * sc)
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
    kde_rel: object = None           # KDE 4D fitur relatif-wajah (TRAIN)
    kde_rel_ref: float = 0.0
    cls: object = None               # SVC RBF khusus gestur (dilatih pada crop tangan TRAIN)

    @property
    def n_cls(self) -> int:
        return len(self.class_names)

    def scan(self, img: np.ndarray):
        small, s = _prep(img, self.cfg.max_side)
        h, w = small.shape[:2]
        wins = make_windows(w, h, self.anchors, self.cfg.scales, self.cfg.stride_frac)
        if len(wins) == 0:
            wins = np.array([[0, 0, w, h]], dtype=np.int32)
        feats = window_features(small, wins)
        hogn = np.linalg.norm(feats[:, :HOG_DIM], axis=1)
        scores = np.c_[self.clf.decision_function(feats), hogn]
        return small, s, wins, scores, detect_faces(small)

    def adjust_parts(self, wins, hw, faces) -> np.ndarray:
        parts = np.zeros((len(wins), 3), np.float32)
        h, w = hw
        if self.kde is not None:
            c = np.c_[(wins[:, 0] + wins[:, 2]) / 2 / w, (wins[:, 1] + wins[:, 3]) / 2 / h]
            parts[:, 0] = np.maximum(self.kde.score_samples(c) - self.kde_ref, self.cfg.prior_clip)
        face = largest_face(faces)
        if face is not None and self.kde_rel is not None:
            parts[:, 1] = np.maximum(self.kde_rel.score_samples(rel_features(wins, face)) - self.kde_rel_ref,
                                     self.cfg.prior_clip)
        if len(faces):
            area = (wins[:, 2] - wins[:, 0]) * (wins[:, 3] - wins[:, 1])
            for f in faces:
                ix = np.clip(np.minimum(wins[:, 2], f[2]) - np.maximum(wins[:, 0], f[0]), 0, None)
                iy = np.clip(np.minimum(wins[:, 3], f[3]) - np.maximum(wins[:, 1], f[1]), 0, None)
                parts[:, 2] -= np.minimum(1.0, ix * iy / area / self.cfg.face_overlap_full)
        return parts

    def window_score(self, scores, parts, lam_prior=None, lam_face=None, lam_rel=None,
                     bg_weight=None, min_hog=None) -> np.ndarray:
        c = self.cfg
        lp = c.lam_prior if lam_prior is None else lam_prior
        lf = c.lam_face if lam_face is None else lam_face
        lr = c.lam_rel if lam_rel is None else lam_rel
        bw = c.bg_weight if bg_weight is None else bg_weight
        mh = c.min_hog if min_hog is None else min_hog
        n = self.n_cls
        ws = scores[:, :n].max(axis=1) - bw * scores[:, n] + parts @ np.array([lp, lr, lf], np.float32)
        if mh > 0:
            ws = np.where(scores[:, n + 1] < mh, ws - 100.0, ws)
        return ws

    def window_adjust(self, wins, hw, faces, lam_prior=None, lam_face=None, lam_rel=None) -> np.ndarray:
        lp = self.cfg.lam_prior if lam_prior is None else lam_prior
        lf = self.cfg.lam_face if lam_face is None else lam_face
        lr = self.cfg.lam_rel if lam_rel is None else lam_rel
        return self.adjust_parts(wins, hw, faces) @ np.array([lp, lr, lf], np.float32)

    def decide(self, wins, scores, hw, faces, lam_prior=None, lam_face=None, lam_rel=None,
               bg_weight=None, min_hog=None, parts=None):
        fg = scores[:, : self.n_cls]
        if parts is None:
            parts = self.adjust_parts(wins, hw, faces)
        win_score = self.window_score(scores, parts, lam_prior, lam_face, lam_rel, bg_weight, min_hog)
        best = int(win_score.argmax())
        iou = iou_matrix(wins[best], wins)
        idx = np.where(iou >= self.cfg.vote_iou)[0]
        idx = idx[np.argsort(-win_score[idx])][: self.cfg.vote_topk]
        mean_fg = fg[idx].mean(axis=0)
        cls = int(mean_fg.argmax())
        e = np.exp(mean_fg - mean_fg.max())
        return cls, float(e[cls] / e.sum()), best, win_score

    def refine_and_classify(self, small, coarse_box, faces):
        h, w = small.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in coarse_box]
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        cand = []
        for sc in (0.8, 1.0, 1.25):
            for ar in (0.8, 1.0, 1.25):
                nw, nh = bw * sc * np.sqrt(ar), bh * sc / np.sqrt(ar)
                for dx in (-0.2, 0.0, 0.2):
                    for dy in (-0.2, 0.0, 0.2):
                        ccx, ccy = cx + dx * bw, cy + dy * bh
                        b = (int(max(0, ccx - nw / 2)), int(max(0, ccy - nh / 2)),
                             int(min(w, ccx + nw / 2)), int(min(h, ccy + nh / 2)))
                        if b[2] - b[0] >= 24 and b[3] - b[1] >= 24:
                            cand.append(b)
        wins = np.unique(np.array(cand + [tuple(int(v) for v in coarse_box)], np.int32), axis=0)
        feats = window_features(small, wins)
        sc_det = self.clf.decision_function(feats)
        full = np.c_[sc_det, np.linalg.norm(feats[:, :HOG_DIM], axis=1)]
        ws = self.window_score(full, self.adjust_parts(wins, (h, w), faces))
        best = int(ws.argmax())
        iou = iou_matrix(wins[best], wins)
        idx = np.where(iou >= 0.5)[0]
        idx = idx[np.argsort(-ws[idx])][: self.cfg.refine_top]
        if self.cls is not None:
            mean = self.cls.decision_function(feats[idx]).mean(axis=0)
        else:
            mean = sc_det[idx][:, : self.n_cls].mean(axis=0)
        k = int(mean.argmax())
        e = np.exp(mean - mean.max())
        return k, float(e[k] / e.sum()), wins[best]

    def predict(self, img_bgr: np.ndarray, with_visuals: bool = True) -> Prediction:
        t0 = time.perf_counter()
        small, s, wins, scores, faces = self.scan(img_bgr)
        cls, conf, best, win_score = self.decide(wins, scores, small.shape[:2], faces)
        sbox = wins[best]
        if self.cfg.refine:
            cls, conf, sbox = self.refine_and_classify(small, sbox, faces)
        elif self.cls is not None:
            f = window_features(small, sbox[None])
            m = self.cls.decision_function(f)[0]
            cls = int(m.argmax()); e = np.exp(m - m.max()); conf = float(e[cls] / e.sum())
        box = (np.asarray(sbox) / s).astype(int)
        h0, w0 = img_bgr.shape[:2]
        box = (int(max(0, box[0])), int(max(0, box[1])), int(min(w0, box[2])), int(min(h0, box[3])))
        time_ms = (time.perf_counter() - t0) * 1000

        pred = Prediction(label=self.class_names[cls], confidence=conf, boxes=[box], time_ms=time_ms)
        if with_visuals:
            pred.visuals = self._visuals(img_bgr, box, wins, win_score, small.shape[:2], s,
                                         pred.label, conf, faces)
        return pred

    def classify_features(self, feats: np.ndarray) -> np.ndarray:
        return (self.cls.decision_function(feats) if self.cls is not None
                else self.clf.decision_function(feats)[:, : self.n_cls])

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
                     "class_names": self.class_names, "cfg": self.cfg,
                     "kde": self.kde, "kde_ref": self.kde_ref,
                     "kde_rel": self.kde_rel, "kde_rel_ref": self.kde_rel_ref, "cls": self.cls}, path, compress=3)

    @classmethod
    def load(cls, path: str) -> RPSClassic:
        d = joblib.load(path)
        return cls(d["clf"], d["anchors"], d["class_names"], d["cfg"], d.get("kde"), d.get("kde_ref", 0.0),
                   d.get("kde_rel"), d.get("kde_rel_ref", 0.0), d.get("cls"))

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CARD_W, CARD_H = 200, 280          # rasio kartu poker 63x88 mm ~= 0.714
CARD_AR = CARD_W / CARD_H
PROC_SIDE = 640                    # sisi terpanjang citra kerja


@dataclass
class Localization:
    quad: np.ndarray               # 4x2 (tl,tr,br,bl) pada koordinat citra asli
    warped: np.ndarray             # CARD_H x CARD_W x 3
    mask: np.ndarray               # mask kandidat terpilih (ukuran citra kerja)
    score: float
    found: bool                    # False -> fallback seluruh citra


def order_points(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype=np.float32)


def _portrait(q: np.ndarray) -> np.ndarray:
    if np.linalg.norm(q[0] - q[1]) > np.linalg.norm(q[0] - q[3]):
        q = q[[3, 0, 1, 2]]
    return q


def _masks(small: np.ndarray) -> dict[str, np.ndarray]:
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    v_t, _ = cv2.threshold(hsv[..., 2], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    white = ((hsv[..., 2] > max(v_t, 140)) & (hsv[..., 1] < 70)).astype(np.uint8) * 255
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    return {"otsu": otsu, "otsu_inv": cv2.bitwise_not(otsu), "white": white, "edges": edges}


def _clean(m: np.ndarray, name: str) -> np.ndarray:
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    if name != "edges":
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k5, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k15, iterations=2)  # tutup lubang simbol/pip
    return m


def _quad_from_contour(c: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    hull_area = cv2.contourArea(hull)
    for eps in (0.02, 0.03, 0.045, 0.06, 0.08):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4 and cv2.contourArea(ap) >= 0.9 * hull_area:
            return order_points(ap.reshape(4, 2))
    return order_points(cv2.boxPoints(cv2.minAreaRect(hull)))


def _score(c: np.ndarray, img_area: float) -> float:
    area = cv2.contourArea(c)
    frac = area / img_area
    if frac < 0.03 or frac > 0.9:
        return 0.0
    hull = cv2.convexHull(c)
    ha = cv2.contourArea(hull)
    (_, _), (w, h), _ = cv2.minAreaRect(hull)
    if min(w, h) < 5 or ha < 1:
        return 0.0
    rectangularity = ha / (w * h)
    solidity = area / ha
    ar = min(w, h) / max(w, h)
    ar_score = np.exp(-(((ar - CARD_AR) / 0.15) ** 2))
    return float(rectangularity ** 2 * solidity * ar_score * (0.5 + min(frac, 0.5)))


def warp_card(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    dst = np.array([[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(_portrait(quad), dst)
    return cv2.warpPerspective(img, M, (CARD_W, CARD_H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def localize_card(img: np.ndarray) -> Localization:
    h0, w0 = img.shape[:2]
    s = PROC_SIDE / max(h0, w0)
    small = cv2.resize(img, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
    s = small.shape[1] / w0
    area = float(small.shape[0] * small.shape[1])

    best = (0.0, None, None)
    for name, m in _masks(small).items():
        m = _clean(m, name)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            sc = _score(c, area)
            if sc > best[0]:
                best = (sc, c, m)

    if best[1] is None:   # fallback: seluruh citra dianggap kartu
        quad = np.array([[0, 0], [w0 - 1, 0], [w0 - 1, h0 - 1], [0, h0 - 1]], np.float32)
        return Localization(quad, warp_card(img, quad), np.zeros(small.shape[:2], np.uint8), 0.0, False)

    quad = _quad_from_contour(best[1]) / s            # kembali ke koordinat citra asli
    return Localization(quad, warp_card(img, quad), best[2], best[0], True)

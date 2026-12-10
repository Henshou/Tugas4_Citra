import cv2
import numpy as np

FEAT_W, FEAT_H = 80, 112
_HOG = cv2.HOGDescriptor((FEAT_W, FEAT_H), (16, 16), (8, 8), (8, 8), 9)
CORNER_W, CORNER_H = 32, 48
_HOG_C = cv2.HOGDescriptor((CORNER_W, CORNER_H), (16, 16), (8, 8), (8, 8), 9)
GRID = (4, 3)  # baris x kolom untuk fitur warna spasial


def corner_crop(card_bgr: np.ndarray) -> np.ndarray:
    h, w = card_bgr.shape[:2]
    return card_bgr[: int(h * 0.34), : int(w * 0.30)]


def _color_grid(small_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    hch, sch, vch = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = (((hch < 10) | (hch > 168)) & (sch > 100) & (vch > 80)).astype(np.float32)
    dark = (vch < 90).astype(np.float32)
    feats = []
    gh, gw = GRID
    H, W = red.shape
    for m in (red, dark):
        for i in range(gh):
            for j in range(gw):
                feats.append(m[i * H // gh:(i + 1) * H // gh, j * W // gw:(j + 1) * W // gw].mean())
    return np.array(feats, dtype=np.float32)


def card_features(warped_bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(warped_bgr, (FEAT_W, FEAT_H), interpolation=cv2.INTER_AREA)
    hog = _HOG.compute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)).ravel()
    c = cv2.resize(corner_crop(warped_bgr), (CORNER_W, CORNER_H), interpolation=cv2.INTER_AREA)
    hog_c = _HOG_C.compute(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)).ravel() * 1.5
    color = _color_grid(small) * 4.0
    return np.concatenate([hog, hog_c, color]).astype(np.float32)


def hog_image(warped_bgr: np.ndarray) -> np.ndarray:
    from skimage import exposure
    from skimage.feature import hog

    g = cv2.cvtColor(cv2.resize(warped_bgr, (FEAT_W * 2, FEAT_H * 2)), cv2.COLOR_BGR2GRAY)
    _, img = hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
    img = exposure.rescale_intensity(img, out_range=(0, 255)).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

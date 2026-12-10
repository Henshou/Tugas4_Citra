import cv2
import numpy as np

WIN = 64                      # patch dinormalisasi ke 64x64
COLOR_W = 2.0                 # bobot fitur warna terhadap HOG
USE_LBP = True                # ubah ke False + latih ulang untuk ablasi (HOG+warna saja)
LBP_W = 1.5                   # bobot fitur LBP
HOG_DIM = 1764                # 7x7 blok x 36
_HOG = cv2.HOGDescriptor((WIN, WIN), (16, 16), (8, 8), (8, 8), 9)


def _build_uniform_lut() -> np.ndarray:
    lut = np.zeros(256, np.uint8)
    for code in range(256):
        bits = [(code >> k) & 1 for k in range(8)]
        trans = sum(bits[k] != bits[(k + 1) % 8] for k in range(8))
        lut[code] = sum(bits) if trans <= 2 else 9
    return lut


_LUT = _build_uniform_lut()
_OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp_features(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    code = np.zeros(c.shape, np.uint8)
    for k, (dy, dx) in enumerate(_OFFS):
        nb = g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx]
        code |= ((nb >= c).astype(np.uint8) << k)
    bins = _LUT[code]
    h, w = bins.shape
    out = []
    for i in range(2):
        for j in range(2):
            cell = bins[i * h // 2:(i + 1) * h // 2, j * w // 2:(j + 1) * w // 2]
            hist = np.bincount(cell.ravel(), minlength=10).astype(np.float32)
            out.append(hist / (hist.sum() + 1e-6))
    return np.sqrt(np.concatenate(out)) * LBP_W


def patch_features(patch_bgr: np.ndarray) -> np.ndarray:
    p = cv2.resize(patch_bgr, (WIN, WIN), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    hog = _HOG.compute(gray).ravel()
    ycc = cv2.cvtColor(p, cv2.COLOR_BGR2YCrCb)
    hist = cv2.calcHist([ycc], [1, 2], None, [8, 8], [0, 256, 0, 256]).ravel()
    hist = np.sqrt(hist / (hist.sum() + 1e-6)) * COLOR_W
    parts = [hog, hist] + ([lbp_features(gray)] if USE_LBP else [])
    return np.concatenate(parts).astype(np.float32)


def skin_mask(bgr: np.ndarray) -> np.ndarray:
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    m = cv2.inRange(ycc, (0, 133, 77), (255, 173, 127))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)


def hog_image(patch_bgr: np.ndarray) -> np.ndarray:
    from skimage import exposure
    from skimage.feature import hog

    g = cv2.cvtColor(cv2.resize(patch_bgr, (WIN * 2, WIN * 2)), cv2.COLOR_BGR2GRAY)
    _, img = hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
    img = exposure.rescale_intensity(img, out_range=(0, 255)).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

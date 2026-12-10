import cv2
import numpy as np

WIN = 64                      # patch dinormalisasi ke 64x64
COLOR_W = 2.0                 # bobot fitur warna terhadap HOG
_HOG = cv2.HOGDescriptor((WIN, WIN), (16, 16), (8, 8), (8, 8), 9)


def patch_features(patch_bgr: np.ndarray) -> np.ndarray:
    p = cv2.resize(patch_bgr, (WIN, WIN), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    hog = _HOG.compute(gray).ravel()
    ycc = cv2.cvtColor(p, cv2.COLOR_BGR2YCrCb)
    hist = cv2.calcHist([ycc], [1, 2], None, [8, 8], [0, 256, 0, 256]).ravel()
    hist = np.sqrt(hist / (hist.sum() + 1e-6)) * COLOR_W
    return np.concatenate([hog, hist]).astype(np.float32)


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

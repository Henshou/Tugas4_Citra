from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import joblib
import numpy as np

from tugas4.common.types import Prediction
from tugas4.classic_cards.features import card_features, corner_crop, hog_image
from tugas4.classic_cards.localize import localize_card


def _softmax(x: np.ndarray, t: float = 1.0) -> np.ndarray:
    e = np.exp((x - x.max()) / t)
    return e / e.sum()


@dataclass
class CardClassic:
    clf: object            # LinearSVC / KNeighborsClassifier
    class_names: list
    kind: str              # "svm" | "knn"

    def _scores(self, feat: np.ndarray):
        f = feat[None]
        if self.kind == "svm":
            sc = self.clf.decision_function(f)[0]
            return sc, _softmax(sc, 0.3)
        p = self.clf.predict_proba(f)[0]
        return p, p

    def predict(self, img_bgr: np.ndarray, with_visuals: bool = True) -> Prediction:
        t0 = time.perf_counter()
        loc = localize_card(img_bgr)
        sc, prob = self._scores(card_features(loc.warped))
        k = int(np.argmax(sc))
        cls_id = int(self.clf.classes_[k])
        time_ms = (time.perf_counter() - t0) * 1000

        q = loc.quad
        box = (int(q[:, 0].min()), int(q[:, 1].min()), int(q[:, 0].max()), int(q[:, 1].max()))
        pred = Prediction(label=self.class_names[cls_id], confidence=float(prob[k]),
                          boxes=[box], time_ms=time_ms)
        if with_visuals:
            pred.visuals = self._visuals(img_bgr, loc, pred)
        return pred

    def _visuals(self, img, loc, pred):
        drawn = img.copy()
        cv2.polylines(drawn, [loc.quad.astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 0), 3)
        x1, y1 = pred.boxes[0][:2]
        cv2.putText(drawn, f"{pred.label} {pred.confidence:.2f}", (max(0, x1), max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
        mask = cv2.resize(loc.mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        return {
            "1. Hasil lokalisasi + label": drawn,
            "2. Mask kandidat kartu": cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
            "3. Kartu terkoreksi perspektif": loc.warped,
            "4. Pojok indeks (rank+suit)": cv2.resize(corner_crop(loc.warped), None, fx=2, fy=2),
            "5. Visualisasi HOG": hog_image(loc.warped),
        }

    def save(self, path: str):
        joblib.dump({"clf": self.clf, "class_names": self.class_names, "kind": self.kind}, path, compress=3)

    @classmethod
    def load(cls, path: str) -> "CardClassic":
        d = joblib.load(path)
        return cls(d["clf"], d["class_names"], d["kind"])

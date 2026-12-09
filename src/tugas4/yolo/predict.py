from ultralytics import YOLO
import numpy as np

from tugas4.common.timer import Timer
from tugas4.common.types import Prediction


class YoloPredict:
    def __init__(self, weights: str, conf: float = 0.25, iou: float = 0.7):
        self.weights, self.conf, self.iou = weights, conf, iou

    def load(self):
        self.model = YOLO(self.weights)
        self.model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)

    def predict(self, image) -> Prediction:
        with Timer() as t:
            r = self.model.predict(image, conf=self.conf, iou=self.iou, verbose=False)[0]

        if len(r.boxes) == 0:
            return Prediction(label=None, time_ms=t.ms, visuals={"detection": image})

        boxes = [(*b.xyxy[0].tolist(), self.model.names[int(b.cls)], float(b.conf))
                 for b in r.boxes]
        best = max(boxes, key=lambda b: b[5]) 
        return Prediction(
            label=best[4], confidence=best[5], boxes=boxes,
            visuals={"detection": r.plot()}, 
            time_ms=t.ms,
        )
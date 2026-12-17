import argparse
import time

import cv2
from ultralytics import YOLO

from tugas4.yolo.train import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=["rps", "cards"])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    model = YOLO(str(ROOT / "models" / f"{a.problem}_yolo.pt"))
    model.predict(cv2.UMat(480, 640, cv2.CV_8UC3).get(), verbose=False)  

    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)  
    if not cap.isOpened():
        raise SystemExit("Kamera tidak bisa dibuka.")

    prev = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, conf=a.conf, iou=a.iou, imgsz=a.imgsz, verbose=False)[0]
        out = r.plot() 

        now = time.perf_counter()
        fps = 1 / (now - prev); prev = now
        cv2.putText(out, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow(f"YOLO {a.problem} (q = keluar, s = simpan)", out)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):  # simpan frame untuk bahan analisis kegagalan
            (ROOT / "results" / "webcam").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(ROOT / "results" / "webcam" / f"{a.problem}_{int(time.time())}.jpg"), out)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
from ultralytics import YOLO


def eval_map(weights: str, data_yaml: str, split: str = "valid") -> dict:
    m = YOLO(weights).val(data=data_yaml, split=split, conf=0.001, iou=0.6, verbose=False)
    return {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
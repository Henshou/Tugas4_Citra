import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]  
DATASETS = {"rps": "rock-paper-scissors", "cards": "playing-cards"}


def make_yaml(problem: str) -> Path:
    ds = ROOT / "data" / DATASETS[problem]
    cfg = yaml.safe_load(open(ds / "data.yaml"))
    cfg.update(path=str(ds), train="train/images", val="valid/images", test="test/images")
    out = ROOT / "configs" / f"{problem}.yaml"
    yaml.safe_dump(cfg, open(out, "w"), sort_keys=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=["rps", "cards"])
    ap.add_argument("--model", default="models/pretrained/yolo11n.pt")  
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()

    data = make_yaml(a.problem)
    model = YOLO(a.model)
    model.train(
        data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        seed=0, patience=15,
        workers=a.workers,
        fliplr=0.0 if a.problem == "cards" else 0.5,  
        project=str(ROOT / "runs"), name=a.problem, exist_ok=True,
    )
    shutil.copy(ROOT / "runs" / a.problem / "weights" / "best.pt",
                ROOT / "models" / f"{a.problem}_yolo.pt")


if __name__ == "__main__":
    main()
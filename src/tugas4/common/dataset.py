from pathlib import Path
import cv2
import yaml

IMG_EXT = {".jpg", ".jpeg", ".png"}


def load_class_names(yaml_path: str) -> list[str]:
    names = yaml.safe_load(open(yaml_path))["names"]
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def iter_split(root: str, split: str):
    root = Path(root)
    for img_path in sorted((root / split / "images").iterdir()):
        if img_path.suffix.lower() not in IMG_EXT:
            continue
        label_path = root / split / "labels" / (img_path.stem + ".txt")
        class_id = int(label_path.read_text().split()[0])  # 1 bbox per citra
        yield cv2.imread(str(img_path)), class_id
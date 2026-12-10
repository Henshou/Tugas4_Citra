import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from tugas4.common.types import Prediction
from tugas4.yolo.predict import YoloPredict

ROOT = Path(__file__).resolve().parents[3]
PROBLEMS = {"RPS": "rps", "Kartu Remi": "cards"}
METHODS = {"Klasik": "classic", "YOLO": "yolo"}
PANEL = 420  


class StubPredictor:
    """Pengganti sementara untuk metode yang belum selesai."""
    def __init__(self, name): self.name = name
    def load(self): pass
    def predict(self, image):
        return Prediction(label=f"belum tersedia ({self.name})", visuals={"input": image})


def build_predictor(problem: str, method: str):
    if method == "yolo":
        return YoloPredict(str(ROOT / "models" / f"{problem}_yolo.pt"))  
    try:  
        if problem == "rps":
            from tugas4.rps_classic.predict import RPSClassic as Cls
        else:
            from tugas4.cards_classic.predict import CardsClassic as Cls
        return Cls()
    except ImportError:
        return StubPredictor(f"{problem} klasik")


def to_photo(bgr: np.ndarray) -> ImageTk.PhotoImage:
    if bgr.ndim == 2:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    img.thumbnail((PANEL, PANEL))
    return ImageTk.PhotoImage(img)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("IF4073 Tugas 4 - Object Recognition")
        self.cache = {}          
        self.image = None
        self.visuals = {}
        self._photos = []        

        top = ttk.Frame(self, padding=8); top.pack(fill="x")
        ttk.Button(top, text="Pilih Citra...", command=self.open_image).pack(side="left")
        self.problem = ttk.Combobox(top, values=list(PROBLEMS), state="readonly", width=12)
        self.problem.current(0); self.problem.pack(side="left", padx=6)
        self.method = ttk.Combobox(top, values=list(METHODS), state="readonly", width=8)
        self.method.current(0); self.method.pack(side="left")
        ttk.Button(top, text="Proses", command=self.run).pack(side="left", padx=6)

        mid = ttk.Frame(self, padding=8); mid.pack()
        left = ttk.LabelFrame(mid, text="Citra masukan"); left.grid(row=0, column=0, padx=4)
        right = ttk.LabelFrame(mid, text="Visualisasi / hasil"); right.grid(row=0, column=1, padx=4)
        self.in_lbl = ttk.Label(left); self.in_lbl.pack()
        self.vis_box = ttk.Combobox(right, state="readonly"); self.vis_box.pack(fill="x")
        self.vis_box.bind("<<ComboboxSelected>>", lambda e: self.show_visual())
        self.vis_lbl = ttk.Label(right); self.vis_lbl.pack()

        self.result = tk.StringVar(value="Pilih citra, lalu klik Proses.")
        ttk.Label(self, textvariable=self.result, font=("Segoe UI", 12), padding=8).pack()

    def open_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Citra", "*.jpg *.jpeg *.png *.bmp"), ("Semua", "*.*")])
        if not path:
            return
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            self.result.set("Gagal membaca citra."); return
        self.image = img
        self._photos = [to_photo(img)]
        self.in_lbl.config(image=self._photos[0])
        self.vis_lbl.config(image="")
        self.vis_box.set(""); self.vis_box["values"] = ()
        self.result.set(f"Citra dimuat: {Path(path).name}")

    def get_predictor(self):
        key = (PROBLEMS[self.problem.get()], METHODS[self.method.get()])
        if key not in self.cache:
            self.result.set("Memuat model..."); self.update_idletasks()
            p = build_predictor(*key)
            p.load()            
            self.cache[key] = p
        return self.cache[key]

    def run(self):
        if self.image is None:
            self.result.set("Pilih citra dulu."); return
        try:
            res = self.get_predictor().predict(self.image)
        except Exception as e:  
            self.result.set(f"Error: {e}"); return
        self.visuals = res.visuals
        self.vis_box["values"] = list(self.visuals)
        if self.visuals:
            self.vis_box.current(len(self.visuals) - 1) 
            self.show_visual()
        conf = f" | confidence: {res.confidence:.2f}" if res.confidence is not None else ""
        label = res.label if res.label is not None else "tidak terdeteksi"
        self.result.set(f"Label: {label}{conf} | waktu: {res.time_ms:.1f} ms")

    def show_visual(self):
        img = self.visuals.get(self.vis_box.get())
        if img is not None:
            photo = to_photo(img)
            self._photos = self._photos[:1] + [photo]
            self.vis_lbl.config(image=photo)


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
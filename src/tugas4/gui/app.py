from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from tugas4.classic_cards.model import CardClassic
from tugas4.classic_rps.model import RPSClassic
from tugas4.yolo.predict import YoloPredict

ROOT = Path(__file__).resolve().parents[3]
PROBLEMS = {"Gestur RPS": "rps", "Kartu Remi": "cards"}
METHODS = {"Klasik": "classic", "YOLO": "yolo"}

BG = "#0c0a0f"           
SIDEBAR = "#131018"     
CARD = "#1b1624"        
VIEW = "#070609"        
BORDER = "#332940"        
ACCENT = "#7e22ce"        
ACCENT_HOVER = "#dc2626" 
TEXT = "#f4f1f8"        
MUTED = "#988ca6"        
GOOD = "#e11d48"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def build_predictor(problem: str, method: str):
    if method == "yolo":
        return YoloPredict(str(ROOT / "models" / f"{problem}_yolo.pt"))
    if method == "classic":
        if problem == "rps":
            return RPSClassic.load(str(ROOT / "models" / "classic_rps.joblib"))
        elif problem == "cards":
            return CardClassic.load(str(ROOT / "models" / "classic_cards.joblib"))
        raise ValueError(f"Unknown problem: {problem}")
    raise ValueError(f"Unknown method: {method}")


def to_ctk_image(img: np.ndarray, w: int, h: int) -> ctk.CTkImage:
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    code = cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB
    pil = Image.fromarray(cv2.cvtColor(img, code))
    pil.thumbnail((max(w, 50), max(h, 50)))
    return ctk.CTkImage(light_image=pil, dark_image=pil, size=pil.size)


class ImagePanel(ctk.CTkFrame):

    def __init__(self, master, title, placeholder):
        super().__init__(master, fg_color=CARD, corner_radius=14,
                         border_width=1, border_color=BORDER)
        self.placeholder = placeholder
        self.array = None
        self._photo = None
        self._job = None

        self.header = ctk.CTkFrame(self, fg_color="transparent")
        self.header.pack(fill="x", padx=16, pady=(12, 8))
        ctk.CTkLabel(self.header, text=title, text_color=TEXT,
                     font=ctk.CTkFont(size=15, weight="bold")).pack(side="left")

        self.holder = ctk.CTkFrame(self, fg_color=VIEW, corner_radius=10)
        self.holder.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.body = ctk.CTkLabel(self.holder, text=placeholder, text_color=MUTED,
                                 font=ctk.CTkFont(size=13))
        self.body.place(relx=0.5, rely=0.5, anchor="center")
        self.holder.bind("<Configure>", self._on_resize)

    def set_image(self, img):
        self.array = img
        self._render()

    def clear(self, text=None):
        self.array = None
        self._photo = None
        self.body.configure(image="", text=text or self.placeholder)

    def _on_resize(self, _event):
        if self._job is not None:
            self.after_cancel(self._job)
        self._job = self.after(60, self._render)

    def _render(self):
        self._job = None
        if self.array is None:
            return
        w, h = self.holder.winfo_width() - 16, self.holder.winfo_height() - 16
        if w < 60 or h < 60:
            return
        self._photo = to_ctk_image(self.array, w, h)
        self.body.configure(image=self._photo, text="")


class StatCard(ctk.CTkFrame):
    def __init__(self, master, title, with_bar=False):
        super().__init__(master, fg_color=CARD, corner_radius=14,
                         border_width=1, border_color=BORDER)
        ctk.CTkLabel(self, text=title.upper(), text_color=MUTED,
                     font=ctk.CTkFont(size=11, weight="bold")
                     ).pack(anchor="w", padx=18, pady=(14, 0))
        self.value = ctk.CTkLabel(self, text="-", text_color=TEXT, anchor="w", justify="left",
                                  wraplength=300, font=ctk.CTkFont(size=28, weight="bold"))
        self.value.pack(anchor="w", padx=18, pady=(2, 12 if not with_bar else 4))
        self.bar = None
        if with_bar:
            self.bar = ctk.CTkProgressBar(self, height=8, progress_color=GOOD, fg_color=BORDER)
            self.bar.set(0)
            self.bar.pack(fill="x", padx=18, pady=(0, 14))

    def set(self, text, bar=None, color=TEXT):
        self.value.configure(text=text, text_color=color)
        if self.bar is not None:
            self.bar.set(0 if bar is None else max(0.0, min(1.0, bar)))


class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        self.title("IF4073 Tugas 4 - Object Recognition")
        self.geometry("1280x780")
        self.minsize(1080, 660)

        self.cache = {}   
        self.image = None
        self.visuals = {}

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_main()

    def _build_sidebar(self):
        sb = ctk.CTkFrame(self, width=280, corner_radius=0, fg_color=SIDEBAR)
        sb.grid(row=0, column=0, sticky="nsew")
        sb.grid_propagate(False)

        ctk.CTkLabel(sb, text="Object Recognition", text_color=TEXT,
                     font=ctk.CTkFont(size=21, weight="bold")
                     ).pack(anchor="w", padx=22, pady=(26, 0))
        ctk.CTkLabel(sb, text="IF4073 Tugas 4  |  Klasik vs YOLO", text_color=MUTED,
                     font=ctk.CTkFont(size=12)).pack(anchor="w", padx=22, pady=(0, 22))

        self._step(sb, "1", "Jenis Data")
        self.problem = ctk.CTkSegmentedButton(
            sb, values=list(PROBLEMS), command=lambda _: self._on_choice(),
            selected_color=ACCENT, selected_hover_color=ACCENT_HOVER,
            unselected_color=CARD, unselected_hover_color=BORDER, fg_color=CARD)
        self.problem.set("Gestur RPS")
        self.problem.pack(fill="x", padx=22, pady=(0, 18))

        self._step(sb, "2", "Metode")
        self.method = ctk.CTkSegmentedButton(
            sb, values=list(METHODS), command=lambda _: self._on_choice(),
            selected_color=ACCENT, selected_hover_color=ACCENT_HOVER,
            unselected_color=CARD, unselected_hover_color=BORDER, fg_color=CARD)
        self.method.set("Klasik")
        self.method.pack(fill="x", padx=22, pady=(0, 18))

        self._step(sb, "3", "Citra masukan")
        ctk.CTkButton(sb, text="Pilih Citra...", height=40, fg_color=CARD,
                      hover_color=BORDER, border_width=1, border_color=BORDER,
                      text_color=TEXT, command=self.open_image
                      ).pack(fill="x", padx=22, pady=(0, 6))
        self.file_lbl = ctk.CTkLabel(sb, text="Belum ada citra dipilih", text_color=MUTED,
                                     anchor="w", font=ctk.CTkFont(size=12), wraplength=230)
        self.file_lbl.pack(fill="x", padx=24, pady=(0, 18))

        self._step(sb, "4", "Deteksi")
        self.run_btn = ctk.CTkButton(
            sb, text="Proses", height=46, fg_color=ACCENT, hover_color=ACCENT_HOVER,
            font=ctk.CTkFont(size=15, weight="bold"), command=self.run)
        self.run_btn.pack(fill="x", padx=22, pady=(0, 6))

        self.status = ctk.CTkLabel(sb, text="Pilih citra, lalu klik Proses.", text_color=MUTED,
                                   anchor="w", justify="left", wraplength=230,
                                   font=ctk.CTkFont(size=12))
        self.status.pack(side="bottom", fill="x", padx=24, pady=22)

    def _step(self, parent, num, text):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=22, pady=(0, 8))
        ctk.CTkLabel(row, text=num, width=22, height=22, corner_radius=11, fg_color=ACCENT,
                     text_color="white", font=ctk.CTkFont(size=12, weight="bold")
                     ).pack(side="left")
        ctk.CTkLabel(row, text=text, text_color=TEXT,
                     font=ctk.CTkFont(size=13, weight="bold")).pack(side="left", padx=8)

    def _build_main(self):
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        main.grid_columnconfigure((0, 1), weight=1, uniform="panels")
        main.grid_rowconfigure(0, weight=1)

        self.in_panel = ImagePanel(main, "Citra masukan",
                                   "Belum ada citra.\nKlik 'Pilih Citra...' di panel kiri.")
        self.in_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self.out_panel = ImagePanel(main, "Visualisasi / hasil",
                                    "Hasil pemrosesan akan tampil di sini.")
        self.out_panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.stage = ctk.CTkOptionMenu(
            self.out_panel.header, values=["-"], width=170, height=28,
            fg_color=BORDER, button_color=BORDER, button_hover_color=ACCENT,
            command=self._show_stage)
        self.stage.pack(side="right")

        stats = ctk.CTkFrame(main, fg_color="transparent")
        stats.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(16, 0))
        stats.grid_columnconfigure((0, 1, 2), weight=1, uniform="stats")
        self.label_card = StatCard(stats, "Label prediksi")
        self.label_card.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.conf_card = StatCard(stats, "Confidence", with_bar=True)
        self.conf_card.grid(row=0, column=1, sticky="ew", padx=8)
        self.time_card = StatCard(stats, "Waktu pemrosesan")
        self.time_card.grid(row=0, column=2, sticky="ew", padx=(8, 0))

    def _on_choice(self):
        self.out_panel.clear()
        self.stage.configure(values=["-"])
        self.stage.set("-")
        self._reset_result()

    def _reset_result(self):
        self.label_card.set("-")
        self.conf_card.set("-", bar=0)
        self.time_card.set("-")

    def open_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Citra", "*.jpg *.jpeg *.png *.bmp"), ("Semua", "*.*")])
        if not path:
            return
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            self.status.configure(text="Gagal membaca citra.")
            return
        self.image = img
        self.in_panel.set_image(img)
        self.out_panel.clear("Klik 'Proses' untuk menjalankan.")
        self.stage.configure(values=["-"])
        self.stage.set("-")
        self._reset_result()
        self.file_lbl.configure(text=Path(path).name, text_color=TEXT)
        self.status.configure(text="Citra dimuat. Klik Proses.")

    def get_predictor(self):
        key = (PROBLEMS[self.problem.get()], METHODS[self.method.get()])
        if key not in self.cache:
            self.status.configure(text="Memuat model...")
            self.update_idletasks()
            p = build_predictor(*key)
            if key[1] == "yolo":
                p.load()
            self.cache[key] = p
        return self.cache[key]

    def run(self):
        if self.image is None:
            self.status.configure(text="Pilih citra dulu.")
            return
        try:
            res = self.get_predictor().predict(self.image)
        except Exception as e: 
            self.status.configure(text=f"Error: {e}")
            return

        self.visuals = res.visuals
        names = list(self.visuals) or ["-"]
        self.stage.configure(values=names)
        self.stage.set(names[-1])
        self._show_stage(names[-1])

        if res.label is None:
            self.label_card.set("Tidak terdeteksi", color="#f87171")
        else:
            self.label_card.set(str(res.label), color=GOOD)
        if res.confidence is not None:
            self.conf_card.set(f"{res.confidence * 100:.1f}%", bar=float(res.confidence))
        else:
            self.conf_card.set("-", bar=0)
        self.time_card.set(f"{res.time_ms:.1f} ms")
        self.status.configure(text="Selesai.")

    def _show_stage(self, name):
        img = self.visuals.get(name)
        if img is not None:
            self.out_panel.set_image(img)


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
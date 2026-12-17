
import sys
import time
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from tugas4.classic_cards.model import CardClassic
from tugas4.classic_rps.model import RPSClassic
from tugas4.yolo.predict import YoloPredict


ROOT = Path(__file__).resolve().parents[3]

PROBLEMS = {
    "Gestur RPS": "rps",
    "Kartu Remi": "cards"
}

METHODS = {
    "Klasik": "classic",
    "YOLO": "yolo"
}

# Parameter webcam
CAMERA_INDICES = range(5)
CAM_CONF = 0.25
CAM_IOU = 0.7
CAM_IMGSZ = 640

# Warna aplikasi
BG = "#202124"
SIDEBAR = "#292a2d"
CARD = "#303134"
VIEW = "#1c1c1c"
BORDER = "#45464a"

ACCENT = "#4a78a8"
ACCENT_HOVER = "#3b638e"

TEXT = "#e8eaed"
MUTED = "#a0a3a8"
GOOD = "#70a58b"

STOP = "#a94f4f"
STOP_HOVER = "#8e4141"

FONT = "Segoe UI"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def make_font(size=13, weight="normal"):
    return ctk.CTkFont(
        family=FONT,
        size=size,
        weight=weight
    )


def build_predictor(problem: str, method: str):
    if method == "yolo":
        return YoloPredict(
            str(ROOT / "models" / f"{problem}_yolo.pt")
        )

    if method == "classic":
        if problem == "rps":
            return RPSClassic.load(
                str(ROOT / "models" / "classic_rps.joblib")
            )

        elif problem == "cards":
            return CardClassic.load(
                str(ROOT / "models" / "classic_cards.joblib")
            )

        raise ValueError(f"Unknown problem: {problem}")

    raise ValueError(f"Unknown method: {method}")


def to_ctk_image(img: np.ndarray, w: int, h: int) -> ctk.CTkImage:
    if img.dtype != np.uint8:
        img = cv2.normalize(
            img, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

    code = (
        cv2.COLOR_GRAY2RGB
        if img.ndim == 2
        else cv2.COLOR_BGR2RGB
    )

    pil = Image.fromarray(
        cv2.cvtColor(img, code)
    )

    pil.thumbnail((
        max(w, 50),
        max(h, 50)
    ))

    return ctk.CTkImage(
        light_image=pil,
        dark_image=pil,
        size=pil.size
    )


class ImagePanel(ctk.CTkFrame):

    def __init__(self, master, title, placeholder):
        super().__init__(
            master,
            fg_color=CARD,
            corner_radius=8,
            border_width=1,
            border_color=BORDER
        )

        self.placeholder = placeholder
        self.array = None
        self._photo = None
        self._job = None

        self.header = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        self.header.pack(
            fill="x",
            padx=14,
            pady=(12, 8)
        )

        self.title_lbl = ctk.CTkLabel(
            self.header,
            text=title,
            text_color=TEXT,
            font=make_font(14, "bold")
        )
        self.title_lbl.pack(side="left")

        self.holder = ctk.CTkFrame(
            self,
            fg_color=VIEW,
            corner_radius=5
        )
        self.holder.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=(0, 10)
        )

        self.body = ctk.CTkLabel(
            self.holder,
            text=placeholder,
            text_color=MUTED,
            font=make_font(13)
        )
        self.body.place(
            relx=0.5,
            rely=0.5,
            anchor="center"
        )

        self.holder.bind(
            "<Configure>",
            self._on_resize
        )

    def set_image(self, img):
        self.array = img
        self._render()

    def clear(self, text=None):
        self.array = None
        self._photo = None

        self.body.configure(
            image="",
            text=text or self.placeholder
        )

    def _on_resize(self, _event):
        if self._job is not None:
            self.after_cancel(self._job)

        self._job = self.after(
            60,
            self._render
        )

    def _render(self):
        self._job = None

        if self.array is None:
            return

        w = self.holder.winfo_width() - 16
        h = self.holder.winfo_height() - 16

        if w < 60 or h < 60:
            return

        self._photo = to_ctk_image(
            self.array,
            w,
            h
        )

        self.body.configure(
            image=self._photo,
            text=""
        )


class StatCard(ctk.CTkFrame):

    def __init__(self, master, title, with_bar=False):
        super().__init__(
            master,
            fg_color=CARD,
            corner_radius=8,
            border_width=1,
            border_color=BORDER
        )

        ctk.CTkLabel(
            self,
            text=title,
            text_color=MUTED,
            font=make_font(12)
        ).pack(
            anchor="w",
            padx=16,
            pady=(12, 0)
        )

        self.value = ctk.CTkLabel(
            self,
            text="-",
            text_color=TEXT,
            anchor="w",
            justify="left",
            wraplength=300,
            font=make_font(22, "bold")
        )
        self.value.pack(
            anchor="w",
            padx=16,
            pady=(4, 10 if not with_bar else 4)
        )

        self.bar = None

        if with_bar:
            self.bar = ctk.CTkProgressBar(
                self,
                height=7,
                progress_color=ACCENT,
                fg_color=BORDER,
                corner_radius=3
            )
            self.bar.set(0)
            self.bar.pack(
                fill="x",
                padx=16,
                pady=(0, 12)
            )

    def set(self, text, bar=None, color=TEXT):
        self.value.configure(
            text=text,
            text_color=color
        )

        if self.bar is not None:
            self.bar.set(
                0 if bar is None
                else max(0.0, min(1.0, bar))
            )


class App(ctk.CTk):

    def __init__(self):
        super().__init__(fg_color=BG)

        self.title("IF4073 Tugas 4 - Object Recognition")
        self.geometry("1280x780")
        self.minsize(1080, 660)

        self.cache = {}
        self.image = None
        self.visuals = {}

        # Webcam
        self.cap = None
        self.cam_models = {}
        self._last_t = time.perf_counter()

        self.stats_frame = None

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_main()

        self.protocol(
            "WM_DELETE_WINDOW",
            self._on_close
        )

    def _build_sidebar(self):
        sb = ctk.CTkFrame(
            self,
            width=260,
            corner_radius=0,
            fg_color=SIDEBAR
        )
        sb.grid(
            row=0,
            column=0,
            sticky="nsew"
        )
        sb.grid_propagate(False)

        ctk.CTkLabel(
            sb,
            text="Object Recognition",
            text_color=TEXT,
            font=make_font(19, "bold")
        ).pack(
            anchor="w",
            padx=20,
            pady=(24, 2)
        )

        ctk.CTkLabel(
            sb,
            text="IF4073 Tugas 4",
            text_color=MUTED,
            font=make_font(12)
        ).pack(
            anchor="w",
            padx=20,
            pady=(0, 26)
        )

        self._step(sb, "Jenis Data")

        self.problem = ctk.CTkSegmentedButton(
            sb,
            values=list(PROBLEMS),
            command=lambda _: self._on_choice(),
            selected_color=ACCENT,
            selected_hover_color=ACCENT_HOVER,
            unselected_color=CARD,
            unselected_hover_color=BORDER,
            fg_color=CARD,
            font=make_font(12),
            corner_radius=5
        )
        self.problem.set("Gestur RPS")
        self.problem.pack(
            fill="x",
            padx=20,
            pady=(0, 20)
        )

        self._step(sb, "Metode")

        self.method = ctk.CTkSegmentedButton(
            sb,
            values=list(METHODS),
            command=lambda _: self._on_choice(),
            selected_color=ACCENT,
            selected_hover_color=ACCENT_HOVER,
            unselected_color=CARD,
            unselected_hover_color=BORDER,
            fg_color=CARD,
            font=make_font(12),
            corner_radius=5
        )
        self.method.set("Klasik")
        self.method.pack(
            fill="x",
            padx=20,
            pady=(0, 20)
        )

        self._step(sb, "Citra Masukan")

        ctk.CTkButton(
            sb,
            text="Pilih Citra...",
            height=36,
            fg_color=CARD,
            hover_color=BORDER,
            border_width=1,
            border_color=BORDER,
            text_color=TEXT,
            font=make_font(13),
            corner_radius=5,
            command=self.open_image
        ).pack(
            fill="x",
            padx=20,
            pady=(0, 6)
        )

        self.file_lbl = ctk.CTkLabel(
            sb,
            text="Belum ada citra dipilih",
            text_color=MUTED,
            anchor="w",
            font=make_font(11),
            wraplength=215
        )
        self.file_lbl.pack(
            fill="x",
            padx=22,
            pady=(0, 20)
        )

        self._step(sb, "Deteksi")

        self.run_btn = ctk.CTkButton(
            sb,
            text="Proses",
            height=40,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            font=make_font(14, "bold"),
            corner_radius=5,
            command=self.run
        )
        self.run_btn.pack(
            fill="x",
            padx=20,
            pady=(0, 20)
        )

        self._step(sb, "Webcam")

        self.cam_btn = ctk.CTkButton(
            sb,
            text="Mulai Webcam",
            height=36,
            fg_color=CARD,
            hover_color=BORDER,
            border_width=1,
            border_color=BORDER,
            text_color=TEXT,
            font=make_font(13),
            corner_radius=5,
            command=self.toggle_webcam
        )
        self.cam_btn.pack(
            fill="x",
            padx=20,
            pady=(0, 6)
        )

        self.status = ctk.CTkLabel(
            sb,
            text="Pilih citra, lalu klik Proses.",
            text_color=MUTED,
            anchor="w",
            justify="left",
            wraplength=215,
            font=make_font(11)
        )
        self.status.pack(
            side="bottom",
            fill="x",
            padx=22,
            pady=20
        )

    def _step(self, parent, text):
        ctk.CTkLabel(
            parent,
            text=text,
            text_color=TEXT,
            font=make_font(13, "bold")
        ).pack(
            anchor="w",
            padx=20,
            pady=(0, 8)
        )

    def _build_main(self):
        main = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        main.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=18,
            pady=18
        )

        main.grid_columnconfigure(
            (0, 1),
            weight=1,
            uniform="panels"
        )
        main.grid_rowconfigure(0, weight=1)

        self.in_panel = ImagePanel(
            main,
            "Citra Masukan",
            "Belum ada citra.\nPilih citra melalui panel di sebelah kiri."
        )
        self.in_panel.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 7)
        )

        self.out_panel = ImagePanel(
            main,
            "Hasil Pemrosesan",
            "Hasil pemrosesan akan tampil di sini."
        )
        self.out_panel.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=(7, 0)
        )

        self.stage = ctk.CTkOptionMenu(
            self.out_panel.header,
            values=["-"],
            width=150,
            height=27,
            fg_color=CARD,
            button_color=CARD,
            button_hover_color=ACCENT,
            font=make_font(11),
            dropdown_font=make_font(11),
            corner_radius=4,
            command=self._show_stage
        )
        self.stage.pack(side="right")

        # Container statistik
        self.stats_frame = ctk.CTkFrame(
            main,
            fg_color="transparent"
        )
        self.stats_frame.grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(14, 0)
        )

        self.stats_frame.grid_columnconfigure(
            (0, 1, 2),
            weight=1,
            uniform="stats"
        )

        self.label_card = StatCard(
            self.stats_frame,
            "Label Prediksi"
        )
        self.label_card.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=(0, 7)
        )

        self.conf_card = StatCard(
            self.stats_frame,
            "Confidence",
            with_bar=True
        )
        self.conf_card.grid(
            row=0,
            column=1,
            sticky="ew",
            padx=7
        )

        self.time_card = StatCard(
            self.stats_frame,
            "Waktu Pemrosesan"
        )
        self.time_card.grid(
            row=0,
            column=2,
            sticky="ew",
            padx=(7, 0)
        )

    def _on_choice(self):
        if self.cap is not None:
            if METHODS[self.method.get()] != "yolo":
                self.stop_webcam(
                    "Webcam dihentikan (metode bukan YOLO)."
                )
            return

        self.out_panel.clear()
        self.stage.configure(values=["-"])
        self.stage.set("-")
        self._reset_result()

    def _reset_result(self):
        self.label_card.set("-")
        self.conf_card.set("-", bar=0)
        self.time_card.set("-")

    def open_image(self):
        if self.cap is not None:
            self.stop_webcam()

        path = filedialog.askopenfilename(
            filetypes=[
                ("Citra", "*.jpg *.jpeg *.png *.bmp"),
                ("Semua", "*.*")
            ]
        )

        if not path:
            return

        img = cv2.imdecode(
            np.fromfile(path, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        if img is None:
            self.status.configure(
                text="Gagal membaca citra."
            )
            return

        self.image = img
        self.in_panel.set_image(img)

        self.out_panel.clear(
            "Klik Proses untuk menjalankan deteksi."
        )

        self.stage.configure(values=["-"])
        self.stage.set("-")
        self._reset_result()

        self.file_lbl.configure(
            text=Path(path).name,
            text_color=TEXT
        )

        self.status.configure(
            text="Citra berhasil dimuat."
        )

    def get_predictor(self):
        key = (
            PROBLEMS[self.problem.get()],
            METHODS[self.method.get()]
        )

        if key not in self.cache:
            self.status.configure(
                text="Memuat model..."
            )
            self.update_idletasks()

            p = build_predictor(*key)

            if key[1] == "yolo":
                p.load()

            self.cache[key] = p

        return self.cache[key]

    def run(self):
        if self.cap is not None:
            return

        if self.image is None:
            self.status.configure(
                text="Pilih citra terlebih dahulu."
            )
            return

        try:
            res = self.get_predictor().predict(
                self.image
            )
        except Exception as e:
            self.status.configure(
                text=f"Error: {e}"
            )
            return

        self.visuals = res.visuals

        names = list(self.visuals) or ["-"]

        self.stage.configure(values=names)
        self.stage.set(names[-1])
        self._show_stage(names[-1])

        if res.label is None:
            self.label_card.set(
                "Tidak terdeteksi",
                color="#e28b8b"
            )
        else:
            self.label_card.set(
                str(res.label),
                color=GOOD
            )

        if res.confidence is not None:
            self.conf_card.set(
                f"{res.confidence * 100:.1f}%",
                bar=float(res.confidence)
            )
        else:
            self.conf_card.set(
                "-",
                bar=0
            )

        self.time_card.set(
            f"{res.time_ms:.1f} ms"
        )

        self.status.configure(
            text="Pemrosesan selesai."
        )

    def _show_stage(self, name):
        img = self.visuals.get(name)

        if img is not None:
            self.out_panel.set_image(img)

    def toggle_webcam(self):
        if self.cap is None:
            self.start_webcam()
        else:
            self.stop_webcam()

    def _cam_model(self):
        problem = PROBLEMS[self.problem.get()]

        if problem not in self.cam_models:
            self.status.configure(
                text="Memuat model YOLO..."
            )
            self.update_idletasks()

            model = YOLO(
                str(ROOT / "models" / f"{problem}_yolo.pt")
            )

            model.predict(
                np.zeros((480, 640, 3), dtype=np.uint8),
                verbose=False
            )

            self.cam_models[problem] = model

        return self.cam_models[problem]

    def start_webcam(self):
        self.method.set("YOLO")

        backends = (
            [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
            if sys.platform == "win32"
            else [cv2.CAP_ANY]
        )

        cap = None

        for camera_index in CAMERA_INDICES:
            for backend in backends:
                candidate = cv2.VideoCapture(
                    camera_index,
                    backend
                )

                if candidate.isOpened():
                    candidate.set(
                        cv2.CAP_PROP_FRAME_WIDTH,
                        640
                    )
                    candidate.set(
                        cv2.CAP_PROP_FRAME_HEIGHT,
                        480
                    )

                    ok, _ = candidate.read()

                    if ok:
                        cap = candidate
                        break

                candidate.release()

            if cap is not None:
                break

        if cap is None:
            self.status.configure(
                text="Kamera tidak bisa dibuka."
            )
            return

        try:
            self._cam_model()

        except Exception as e:
            cap.release()
            self.status.configure(
                text=f"Error: {e}"
            )
            return

        self.cap = cap

        self.cam_btn.configure(
            text="Hentikan Webcam",
            fg_color=STOP,
            hover_color=STOP_HOVER,
            border_color=STOP
        )

        self.run_btn.configure(
            state="disabled"
        )

        self.in_panel.grid_remove()
        self.stats_frame.grid_remove()

        # Perbesar panel kamera
        self.out_panel.grid_configure(
            column=0,
            columnspan=2,
            padx=0
        )

        self.out_panel.title_lbl.configure(
            text="Kamera Real-time"
        )

        self.stage.pack_forget()

        self.out_panel.clear(
            "Menyalakan kamera..."
        )

        self._reset_result()

        self._last_t = time.perf_counter()

        self._webcam_loop()

    def _webcam_loop(self):
        if self.cap is None:
            return

        ok, frame = self.cap.read()

        if not ok:
            self.stop_webcam(
                "Gagal membaca frame dari kamera."
            )
            return

        try:
            model = self._cam_model()

            t0 = time.perf_counter()

            r = model.predict(
                frame,
                conf=CAM_CONF,
                iou=CAM_IOU,
                imgsz=CAM_IMGSZ,
                verbose=False
            )[0]

            ms = (
                time.perf_counter() - t0
            ) * 1000

            out = r.plot()

        except Exception as e:
            self.stop_webcam(
                f"Error: {e}"
            )
            return

        now = time.perf_counter()

        fps = 1 / max(
            now - self._last_t,
            1e-6
        )

        self._last_t = now

        cv2.putText(
            out,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        self.out_panel.set_image(out)

        self.status.configure(
            text=f"Webcam aktif | {fps:.1f} FPS | {ms:.1f} ms"
        )

        self.after(
            10,
            self._webcam_loop
        )

    def stop_webcam(self, msg="Webcam dihentikan."):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.cam_btn.configure(
            text="Mulai Webcam",
            fg_color=CARD,
            hover_color=BORDER,
            border_color=BORDER
        )

        self.run_btn.configure(
            state="normal"
        )

        self.out_panel.grid_configure(
            column=1,
            columnspan=1,
            padx=(7, 0)
        )

        self.in_panel.grid()
        self.stats_frame.grid()

        self.out_panel.title_lbl.configure(
            text="Hasil Pemrosesan"
        )

        self.stage.pack(side="right")

        if self.image is not None:
            self.in_panel.set_image(
                self.image
            )
        else:
            self.in_panel.clear()

        self.out_panel.clear()

        self.stage.configure(
            values=["-"]
        )
        self.stage.set("-")

        self._reset_result()

        self.status.configure(
            text=msg
        )

    def _on_close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.destroy()


def main():
    App().mainloop()


if __name__ == "__main__":
    main()

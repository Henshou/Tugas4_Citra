# IF4073 Tugas 4: Object Recognition 

Aplikasi pengenalan objek untuk dua permasalahan, dengan dua pendekatan yang dibandingkan:

| Permasalahan | Metode Klasik (tanpa deep learning) | Deep Learning (YOLO) |
|---|---|---|
| **Gestur Rock-Paper-Scissors** (3 kelas) | Segmentasi + ekstraksi fitur + klasifikasi klasik | Fine-tuning YOLO, deteksi bbox + label + confidence |
| **Kartu Remi** (52 kelas) | Deteksi kontur + koreksi perspektif + fitur/template + klasifikasi klasik | Fine-tuning YOLO, deteksi bbox + label + confidence |

Semua metode dapat dipakai lewat **satu aplikasi GUI** yang menampilkan citra masukan, visualisasi pemrosesan antara atau hasil deteksi, label prediksi, dan waktu pemrosesan. 

**Anggota kelompok**

| Nama | NIM |
|---|---|
| _Samuel Gerrard H. Girsang_ | _13523064_ |
| _Nadhif Al Rozin_ | _13523076_ |

---

## 1. Dependensi

### Versi Python
- Python **3.11** (dikunci di `.python-version`; `uv` akan memasangnya otomatis bila belum ada).

### Manajer paket
- [`uv`](https://docs.astral.sh/uv/). Lingkungan direproduksi dari `pyproject.toml` dan `uv.lock`, yang **keduanya disertakan di repositori ini**.

### Library utama

| Library | Kegunaan |
|---|---|
| `opencv-python` | Pemrosesan citra, kontur, morfologi, akses webcam |
| `numpy` | Operasi array |
| `scikit-image` | Ekstraksi fitur klasik (misalnya HOG, LBP) |
| `scikit-learn` | Klasifikasi klasik (SVM/KNN) dan metrik evaluasi |
| `ultralytics` | Fine-tuning dan inferensi YOLO |
| `torch`, `torchvision` | Backend Ultralytics |
| `joblib` | Menyimpan dan memuat classifier/scaler klasik |
| `matplotlib`, `pandas` | Confusion matrix dan tabel hasil |
| `pillow` | Menampilkan citra pada GUI Tkinter |
| `pyyaml` | Membaca dan menulis `data.yaml` (konfigurasi dataset YOLO) |

Daftar lengkap beserta versi yang tepat ada di `pyproject.toml` dan `uv.lock`.

### Model yang digunakan

Semua artefak sudah disertakan di folder `models/`.

| Berkas | Keterangan |
|---|---|
| `models/rps_yolo.pt` | YOLO11n hasil fine-tuning pada train set RPS |
| `models/cards_yolo.pt` | YOLO11n hasil fine-tuning pada train set kartu remi |
| `models/rps_classic/` | Classifier dan artefak preprocessing yang sudah di-fit (RPS klasik) |
| `models/cards_classic/` | Template/classifier dan artefak yang sudah di-fit (kartu klasik) |

Bobot awal YOLO adalah `yolo11n.pt` (pretrained COCO). Bobot ini hanya dibutuhkan saat training ulang dan akan diunduh otomatis oleh Ultralytics.

Parameter inferensi YOLO: `conf = 0.25`, `iou = 0.7`.

---

## 2. Cara Menjalankan

### 2.1 Instalasi

```bash
git clone <url-repositori>
cd <nama-folder-repositori>
uv sync
```

### 2.2 Menjalankan GUI

```bash
uv run app
```

Langkah penggunaan:
1. Klik **Pilih Citra...** dan pilih citra masukan.
2. Pilih **permasalahan** (RPS atau Kartu Remi).
3. Pilih **metode** (Klasik atau YOLO).
4. Klik **Proses**.

GUI menampilkan citra masukan (panel kiri), visualisasi pemrosesan antara atau hasil deteksi (panel kanan, tahap dapat dipilih lewat dropdown), serta label, confidence (bila ada), dan waktu pemrosesan. Waktu yang ditampilkan hanya mencakup preprocessing dan inferensi, tanpa waktu memuat model.

Alternatif tanpa entry point:

```bash
uv run python -m tugas4.gui.app
```

### 2.3 Evaluasi

Dataset resmi yaitu berupa zip dari spesifikasi diekstrak ke folder `data/` sehingga strukturnya menjadi:

```
data/
├── rock-paper-scissors/   (train/ valid/ test/ + data.yaml)
└── playing-cards/         (train/ valid/ test/ + data.yaml)
```

Evaluasi YOLO (accuracy, macro F1, confusion matrix, rata-rata waktu, mAP50, mAP50-95):

```bash
uv run evaluate rps --split test --conf 0.25 --iou 0.7
uv run evaluate cards --split test --conf 0.25 --iou 0.7
```

Hasil (JSON dan gambar confusion matrix) disimpan di `results/`. Argumen `--split` bernilai `valid` (default, untuk pemilihan model dan parameter) atau `test` (evaluasi akhir).

Metode klasik dievaluasi dengan fungsi `evaluate_classification` yang sama (lihat `src/tugas4/evaluation/`).



### 2.4 Training ulang (opsional)

Tidak diperlukan untuk menjalankan program, karena bobot sudah disertakan.

```bash
uv run python -m tugas4.yolo.train rps
uv run python -m tugas4.yolo.train cards --epochs 80
uv run python -m tugas4.yolo.tune rps    
```

Training hanya memakai `train`. Split `valid` hanya untuk memilih checkpoint dan parameter, dan `test` hanya untuk evaluasi akhir.

---

## 3. Struktur Proyek

```
.
├── pyproject.toml
├── uv.lock
├── .python-version
├── configs/                 # data.yaml hasil generate (path absolut, dibuat otomatis)
├── data/                    # dataset (tidak di-commit)
├── models/                  # bobot dan artefak siap pakai
├── results/                 # metrik, confusion matrix, tabel tuning, frame webcam
├── docs/                    # laporan
└── src/tugas4/
    ├── common/              # Prediction, Timer, pembaca dataset
    ├── rps_classic/         # pipeline klasik RPS
    ├── cards_classic/       # pipeline klasik kartu
    ├── yolo/                # train, tune, predict, webcam
    ├── evaluation/          # skrip evaluasi
    └── gui/                 # aplikasi GUI
```

Setiap metode mengekspos kelas dengan `load()` dan `predict(image) -> Prediction`, sehingga GUI dan skrip evaluasi memanggil keempat kombinasi (RPS/Kartu x Klasik/YOLO) dengan cara yang sama.

---

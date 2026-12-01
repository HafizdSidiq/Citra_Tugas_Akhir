# Plat Scanner

**Plat Scanner** — Pengenalan Plat Nomor Kendaraan Indonesia dengan Pengolahan Citra Klasik dan Tesseract OCR. Aplikasi Streamlit untuk membaca plat nomor Indonesia dengan **pengolahan citra klasik** yang transparan: setiap tahap disimpan, ditampilkan, dan diukur waktunya. Detektor YOLO ONNX bersifat **opsional**: bila `models/plat_detector.onnx` tersedia, aplikasi dapat memakainya untuk lokalisasi plat; bila tidak tersedia, aplikasi otomatis memakai metode klasik tanpa error dan tanpa melatih model.

## Menjalankan aplikasi

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`.

### Tesseract OCR

- **Windows**: pasang [UB Mannheim Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki). `core/ocr.py` otomatis mencari `tesseract.exe` di `PATH`, `C:\Program Files\Tesseract-OCR`, dan `%LOCALAPPDATA%\Programs\Tesseract-OCR`. Jika memakai installer Windows, `TESSDATA_PREFIX` diarahkan ke folder `tessdata`-nya otomatis.
- **Linux / Streamlit Cloud**: paket sistem `tesseract-ocr` dipasang otomatis dari `packages.txt`.
- Konfigurasi OCR: `--oem 3 --psm 7` dan `--psm 8` dibandingkan, whitelist `A-Z0-9`, validasi pola `^[A-Z]{1,2}\d{1,5}[A-Z]{1,3}$`, lalu koreksi minimal `0/O`, `1/I`, `8/B`, `5/S`, `2/Z`, `6/G` sesuai posisi huruf/angka.

## Dataset dan lisensi

Dataset: **Indonesian License Plate Dataset** — `juanthomaswijaya/indonesian-license-plate-dataset` ([halaman dataset](https://www.kaggle.com/datasets/juanthomaswijaya/indonesian-license-plate-dataset)). Metadata dataset mencantumkan lisensi **Unknown**. Dataset ini **hanya digunakan untuk keperluan akademik/tugas**; tidak diklaim untuk penggunaan komersial. Dataset penuh **tidak** disertakan di repositori.

Aplikasi **tidak mengunduh seluruh arsip ~2,07 GB**. Untuk galeri contoh, file diambil satu per satu dengan `kagglehub.dataset_download(handle, path="<file>")`. Kredensial Kaggle, bila diperlukan, hanya dibaca dari variabel lingkungan atau `st.secrets` (tidak ditulis di kode):

```toml
[kaggle]
username = "..."
key = "..."
```

Unggahan pengguna diproses di memori dan tidak ditulis ke disk.

## Detektor YOLO ONNX (opsional)

### Prinsip

- **Training dilakukan sekali di luar aplikasi** (lokal GPU atau Google Colab).
- Aplikasi **hanya memuat** `models/plat_detector.onnx` dan membaca `models/metadata.json`.
- Aplikasi **tidak** berisi proses training dan **tidak** mengunduh dataset penuh.
- Dependensi training (`ultralytics`, `torch`, dll.) dipisah ke `requirements-train.txt`.
- Dependensi runtime aplikasi hanya menambah `onnxruntime`.

### Lisensi komponen

- Paket `ultralytics` berlisensi **AGPL-3.0** dan **hanya dipakai untuk training/ekspor di luar aplikasi**.
- Aplikasi runtime **tidak mengimpor `ultralytics`/`torch`**; inferensi deteksi memakai model ONNX lewat `onnxruntime`.
- Dataset sumber berlisensi **Unknown**; penggunaan dibatasi untuk tugas akademik.

### Menyiapkan dataset (di luar aplikasi)

```bash
pip install -r requirements-train.txt
python scripts/prepare_dataset.py --output data/indonesian-license-plate-dataset --force
```

Skrip akan mengunduh dataset via `kagglehub` (kredensial dari variabel lingkungan), memvalidasi pasangan citra-label, menormalisasi label deteksi YOLO, dan menghasilkan `data.yaml` dengan kelas tunggal `plat`.

### Melatih model (lokal GPU)

```bash
python scripts/train_yolo.py \
  --data data/indonesian-license-plate-dataset/data.yaml \
  --model yolo11n.pt \
  --epochs 100 --batch 16 --imgsz 640 --seed 42 --device 0
```

Output:
- `models/plat_detector.onnx` — model ONNX untuk aplikasi (input statis 640x640, opset 12, simplify).
- `models/metadata.json` — versi, tanggal, seed, model dasar, epoch, ukuran, jumlah split, metrik uji, dan SHA-256 ONNX.

### Melatih di Google Colab

Gunakan notebook `notebooks/train_colab.ipynb`. Langkahnya:
1. Buka notebook di Colab dengan GPU.
2. Pastikan root repo tersedia di working directory.
3. Pasang `requirements-train.txt`.
4. Set kredensial Kaggle lewat environment/secrets Colab (jangan commit).
5. Jalankan sel prepare, train, evaluasi.
6. Unduh `models/plat_detector.onnx`, `models/metadata.json`, dan `models/hasil_evaluasi.json`, lalu commit ke repo.

### Evaluasi klasik vs YOLO (di luar aplikasi / tombol eksplisit)

```bash
python scripts/evaluasi.py --output models/hasil_evaluasi.json
```

Skrip membandingkan metode klasik dan YOLO pada citra uji: recall lokalisasi (IoU >= 0,5), hit top-1, rata-rata jumlah kotak per citra, dan bila teks acuan terisi, akurasi plat dan akurasi per karakter. Hasil disimpan ke `models/hasil_evaluasi.json`.

Halaman **Evaluasi** di aplikasi **hanya membaca** file `models/hasil_evaluasi.json` dan menampilkan tabel perbandingan + metadata model. Perhitungan ulang hanya lewat tombol eksplisit di halaman tersebut. Aplikasi tidak menampilkan angka yang tidak berasal dari file hasil evaluasi.

### Perilaku saat model tidak ada

- Mode lokalisasi **Otomatis**: memakai YOLO bila model tersedia dan mendeteksi plat; jika model tidak ada/gagal, jatuh ke metode klasik.
- Mode **YOLO** eksplisit: menampilkan status/peringatan jika model tidak tersedia, lalu mencoba fallback klasik agar aplikasi tetap berguna.
- Mode **Klasik**: selalu memakai pipeline OpenCV klasik.
- Tidak ada training, tidak ada unduh dataset penuh, dan tidak ada error fatal saat model dihapus.

## Alur pengolahan

1. Deteksi pada citra maksimum 960 px (klasik) atau kotak YOLO pada citra asli (opsional).
2. Grayscale → CLAHE → filter bilateral.
3. Klasik: dua ambang Canny digabung tanpa closing.
4. Klasik: kontur disaring memakai rasio, luas, keterisian, dan penolakan tepi.
5. YOLO: kotak plat diambil dari citra asli dengan margin 5–8%, lalu deskew sederhana bila layak.
6. Koreksi perspektif/resize, crop, binerisasi Otsu/adaptif.
7. Segmentasi karakter kiri-kanan, lalu OCR Tesseract psm 7/8 pada baris rakitan dan plat utuh.
8. Teks dirapikan berdasarkan posisi huruf/angka; koreksi posisi `0/O, 1/I, 8/B, 5/S, 2/Z, 6/G`.
9. Skor kandidat menggabungkan validitas pola plat, keyakinan OCR, geometri, dan skor YOLO (bila ada). Hasil utama adalah skor tertinggi; kandidat teks kosong dibuang.

## Struktur

```text
app.py                  Router Streamlit
pages/
  0_Beranda.py          Beranda
  1_Baca_Plat.py        Baca plat (klasik/YOLO/otomatis)
  2_Evaluasi.py         Evaluasi OCR + perbandingan klasik vs YOLO (baca JSON)
  3_Dataset.py          Info dataset
core/
  pipeline.py           Pipeline klasik + integrasi YOLO opsional
  detector.py           Inferensi ONNX YOLO (tanpa ultralytics/torch)
  ocr.py                Tesseract + koreksi posisi pola plat
  evaluation.py         Prediksi evaluasi OCR
  metrics.py            Metrik evaluasi
  dataset.py            Akses dataset Kaggle per-file
  benchmark.py          Benchmark lokal
  tests/                Pytest
scripts/
  prepare_dataset.py    Siapkan dataset YOLO (di luar aplikasi)
  train_yolo.py         Training + ekspor ONNX + metadata (di luar aplikasi)
  evaluasi.py           Evaluasi klasik vs YOLO -> models/hasil_evaluasi.json
notebooks/
  train_colab.ipynb     Notebook Colab untuk training
models/
  plat_detector.onnx    Artefak model (harus disediakan dari training)
  metadata.json         Metadata + checksum model
  hasil_evaluasi.json   Hasil evaluasi perbandingan (dari scripts/evaluasi.py)
requirements.txt        Dependensi runtime aplikasi
requirements-train.txt  Dependensi training (di luar aplikasi)
packages.txt            Paket sistem Streamlit Cloud (tesseract-ocr)
```

## Pengujian

```bash
python -m pytest core/tests -q
python -m compileall -q app.py core ui pages scripts
```

## Batasan yang diketahui

- Model YOLO tidak dilatih di dalam aplikasi. Tanpa `models/plat_detector.onnx`, aplikasi memakai metode klasik.
- Hasil perbandingan klasik vs YOLO hanya ditampilkan jika `models/hasil_evaluasi.json` tersedia dan berasal dari evaluasi nyata.
- Dataset berlisensi **Unknown**; dipakai hanya untuk keperluan akademik.
- OCR Tesseract dan pipeline klasik memiliki keterbatasan pada foto kecil, miring, blur, atau silau.
- Akurasi teks bergantung pada kualitas potongan plat dan keterbacaan karakter.

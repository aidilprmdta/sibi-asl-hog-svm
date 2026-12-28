# SIBI HOG-SVM

Klasifikasi **24 alfabet statis Sistem Isyarat Bahasa Indonesia (SIBI)** menggunakan ekstraksi fitur **Histogram of Oriented Gradients (HOG)** dan algoritma **Support Vector Machine (SVM)**.

Penelitian ini membandingkan lima model klasifikasi dan menggunakan protokol evaluasi *grouped cross-validation* untuk mengurangi risiko kebocoran data akibat kemiripan gambar (*near-duplicate*).

> **Ruang lingkup:** Penelitian hanya mencakup 24 alfabet statis, yaitu A–I dan K–Y. Huruf J dan Z tidak termasuk karena melibatkan gerakan dinamis.

## Hasil Utama

Model terbaik berdasarkan hasil eksperimen adalah **RBF SVM + PCA** pada skema evaluasi S3.

| Metrik | Hasil |
|---|---:|
| Accuracy | 71,74% |
| Macro Precision | 72,66% |
| Macro Recall | 71,74% |
| Macro F1-score | 71,84% |
| Mean Macro F1 (5-fold) | 71,47% ± 2,25% |

PCA dipilih terutama karena efisiensi komputasi. Peningkatan skor terhadap RBF SVM tanpa PCA sangat kecil dan tidak dapat dianggap sebagai peningkatan yang signifikan.

### Perbandingan Model

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Dummy Classifier | 2,85% | 0,98% |
| KNN | 65,21% | 65,43% |
| Linear SVM | 65,28% | 65,71% |
| RBF SVM | 71,60% | 71,68% |
| **RBF SVM + PCA** | **71,74%** | **71,84%** |

Hasil di atas merupakan metrik *pooled out-of-fold* dari 1.440 prediksi validasi pada skema S3.

## Dataset

Penelitian menggunakan dataset:

**SIBI Indonesian Sign Language Alphabet Image Dataset**  
- Sumber: [Mendeley Data](https://doi.org/10.17632/xdn2gj38xf.1)
- Penulis: Anik Nur Handayani dan Desi Fatkhi Azizah
- Versi: 1 (2026)
- Lisensi: CC BY 4.0
- Jumlah gambar: 1.440
- Jumlah kelas: 24
- Jumlah gambar per kelas: 60
- Format: JPG
- Resolusi sumber: 900 × 900 piksel
- Subset: `Mono_Background`

Seluruh gambar telah diverifikasi terhadap manifest resmi Mendeley menggunakan SHA-256 dengan hasil kecocokan 1.440 dari 1.440 gambar.

**Catatan dataset:**
- Dataset tidak menyediakan identitas penutur.
- Seluruh nilai `signer_id` menggunakan `unknown`.
- Evaluasi lintas penutur (*cross-signer/LOSO*) tidak dapat diklaim dari dataset ini.
- Dataset Kaggle yang sempat dieksplorasi merupakan sumber alternatif dan tidak digunakan dalam eksperimen utama.

Sitasi dataset (APA 7):

> Handayani, A. N., & Azizah, D. F. (2026). *SIBI Indonesian Sign Language Alphabet Image Dataset* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/xdn2gj38xf.1

## Metodologi

### 1. Preprocessing dan Ekstraksi Fitur

Citra diproses menggunakan konfigurasi berikut:

| Parameter | Nilai |
|---|---|
| Ukuran input | 64 × 64 piksel |
| Color space | Grayscale |
| HOG orientations | 9 |
| Pixels per cell | 8 × 8 |
| Cells per block | 2 × 2 |
| Block normalization | L2-Hys |
| Dimensi fitur | 1.764 |

Latar belakang hijau tidak dihilangkan pada preprocessing utama. Tidak ada augmentasi yang diterapkan sebelum pembagian data.

### 2. Model Klasifikasi

Lima model dibandingkan:
1. DummyClassifier sebagai baseline.
2. K-Nearest Neighbors (KNN).
3. Linear Support Vector Machine.
4. RBF Support Vector Machine.
5. RBF SVM dengan Principal Component Analysis (PCA).

Pipeline model menggunakan StandardScaler, PCA (jika digunakan), dan classifier. Seluruh proses fitting dilakukan hanya pada data training di setiap fold untuk menghindari *data leakage*.

### 3. Strategi Evaluasi

Penelitian menggunakan dua skema evaluasi:

**S3 — Evaluasi utama**
- StratifiedGroupKFold.
- 5 fold.
- Random seed 42.
- Pembagian kelompok mempertimbangkan hubungan kemiripan gambar.
- Memastikan satu `group_id` tidak muncul sekaligus pada data training dan validation dalam fold yang sama.

**S1 — Evaluasi pembanding**
- StratifiedKFold.
- 5 fold.
- Random seed 42.
- Tidak mengontrol kelompok kemiripan gambar sehingga berpotensi mengalami *near-duplicate leakage*.
- Digunakan sebagai pembanding, bukan estimasi generalisasi utama.

Empat pasangan lintas kelas dengan prioritas tinggi diperlakukan sebagai hubungan konservatif untuk mencegah pemisahan antar-fold. Pasangan tersebut belum dikonfirmasi sebagai duplikat secara visual.

## Analisis Kesalahan

Kesalahan klasifikasi paling banyak ditemukan pada pasangan alfabet yang memiliki kemiripan bentuk:

| Pola Kesalahan | Jumlah |
|---|---:|
| M → N | 24 |
| V → W | 21 |
| W → V | 16 |
| N → M | 12 |
| Q → P | 12 |

Keterbatasan resolusi HOG 64 × 64 piksel diduga memengaruhi kemampuan model membedakan detail posisi dan jumlah jari.

## Instalasi

### Prasyarat
- Python 3.12 direkomendasikan untuk mereproduksi eksperimen.
- Git.
- GNU Make (opsional untuk menjalankan perintah berbasis Makefile).

Buat virtual environment:

```bash
python -m venv .venv
```

Aktifkan environment pada Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instal dependensi:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Jika konfigurasi development menggunakan dependency group pada `pyproject.toml`, instalasi development juga dapat dilakukan melalui:

```bash
python -m pip install -e ".[dev]"
```

## Menyiapkan Dataset

Unduh dataset dari [Mendeley Data](https://doi.org/10.17632/xdn2gj38xf.1).

Setelah dataset tersedia secara lokal, buat manifest:

```powershell
python scripts\prepare_sibi_dataset.py `
  --input "<folder_dataset>" `
  --output manifests\manifest_sibi2.csv
```

Manifest utama:

```text
manifests/manifest_sibi2.csv
```

Manifest memiliki kolom:

```text
path,label,signer_id,dataset
```

Dataset mentah tidak disertakan dalam repository. Pengguna perlu mengunduh dataset secara terpisah dan menyesuaikan lokasi file sesuai struktur lokal.

## Reproduksi Eksperimen

Eksperimen utama menggunakan manifest SIBI #2 dan konfigurasi:

```text
configs/default.yaml
```

Urutan reproduksi eksperimen:

### 1. Ekstraksi fitur HOG

```powershell
python scripts\extract_hog_stage3.py `
  --manifest manifests\manifest_sibi2.csv `
  --config configs\default.yaml `
  --output data\processed\hog_features_compat
```

### 2. Menjalankan eksperimen Tahap 4

```powershell
python scripts\run_stage4_experiments.py
```

### 3. Menyimpan probabilitas prediksi out-of-fold

```powershell
python scripts\save_stage4_oof_proba.py
```

### 4. Menganalisis kesalahan klasifikasi

```powershell
python scripts\analyze_stage4_errors.py
```

Eksperimen menggunakan seed 42 dan 5 fold. Pembagian kelompok utama menggunakan assignment S3 yang tersimpan dalam artefak eksperimen.

Hasil eksperimen dan artefak pendukung disimpan di direktori `artifacts/reports/` dan `data/processed/`. Direktori tersebut tidak seluruhnya disertakan dalam Git.

## Pengujian

Jalankan seluruh pengujian otomatis:

```bash
python -m pytest -q
```

Atau, jika GNU Make tersedia:

```bash
make test
```

Pengujian mencakup validasi pipeline, preprocessing, ekstraksi HOG, pelatihan model, evaluasi, API, dan komponen demo.

## Fitur Tambahan

Di luar eksperimen akademis, repository juga menyediakan komponen prototipe untuk penggunaan model:

- REST API untuk prediksi gambar.
- Demo webcam.
- Integrasi MediaPipe untuk deteksi tangan.
- Demo teks-ke-suara.
- Antarmuka demo berbasis Streamlit.

Fitur tersebut merupakan komponen implementasi tambahan. Hasil penelitian pada bagian sebelumnya tetap merujuk pada eksperimen klasifikasi citra statis, bukan evaluasi performa sistem real-time.

Dokumentasi API dan demo dapat dilihat pada dokumentasi teknis yang tersedia di repository.

## Struktur Repository

```text
sibi-asl-hog-svm/
├── configs/
│   ├── default.yaml
│   └── ablation_hog.yaml
├── data/
│   └── synthetic/
├── docs/
│   └── LAPORAN_AKADEMIS.md
├── manifests/
│   ├── manifest_sibi2.csv
│   └── README.md
├── scripts/
│   ├── audit_sibi2_quality.py
│   ├── extract_hog_stage3.py
│   ├── run_stage4_experiments.py
│   ├── save_stage4_oof_proba.py
│   ├── analyze_stage4_errors.py
│   └── ...
├── src/
│   └── ...
├── tests/
├── .gitignore
├── Makefile
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Keterbatasan

1. Identitas penutur tidak tersedia sehingga generalisasi lintas penutur belum dapat dievaluasi.
2. Dataset hanya menggunakan latar belakang hijau polos.
3. Resolusi HOG 64 × 64 dapat menghilangkan detail kecil pada posisi jari.
4. Parameter model belum melalui proses hyperparameter tuning.
5. Empat pasangan lintas kelas prioritas tinggi masih memerlukan verifikasi visual.
6. Hasil klasifikasi citra statis tidak otomatis merepresentasikan performa pengenalan gestur secara real-time.

## Pengembangan Selanjutnya

Beberapa pengembangan yang dapat dilakukan:
- Menguji resolusi HOG yang lebih tinggi, misalnya 128 × 128.
- Melakukan hyperparameter tuning dengan tetap menjaga pemisahan data pada outer fold.
- Mengumpulkan dataset dengan identitas penutur untuk evaluasi LOSO.
- Menguji model pada latar belakang yang lebih beragam.
- Melakukan verifikasi visual terhadap pasangan lintas kelas yang masih belum pasti.

## Dokumentasi

- Laporan akademis: [`docs/LAPORAN_AKADEMIS.md`](docs/LAPORAN_AKADEMIS.md)
- Informasi dataset: [`DATASETS.md`](DATASETS.md)
- Dokumentasi manifest: [`manifests/README.md`](manifests/README.md)

## Penggunaan AI

AI digunakan sebagai alat bantu dalam eksplorasi dan audit dataset, pencarian dataset alternatif, pengembangan dan eksekusi script eksperimen, pemeriksaan reproducibility, serta penyusunan dokumentasi.

Keputusan metodologis dan hasil eksperimen didasarkan pada spesifikasi penelitian serta artefak eksperimen yang tercatat. Rincian penggunaan AI tersedia pada Lampiran A laporan akademis.

## Lisensi

Dataset yang digunakan berasal dari Mendeley Data dengan lisensi CC BY 4.0. Lisensi dataset tidak otomatis menentukan lisensi kode dalam repository. Periksa file `LICENSE` untuk ketentuan penggunaan kode proyek.

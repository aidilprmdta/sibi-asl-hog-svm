# SIBI HOG-SVM

Klasifikasi **24 alfabet statis Sistem Isyarat Bahasa Indonesia (SIBI)** menggunakan fitur **Histogram of Oriented Gradients (HOG)** dan **Support Vector Machine (SVM)**.

Penelitian membandingkan lima model dan mengevaluasi pengaruh pembagian data biasa versus pembagian berkelompok yang mempertimbangkan kemiripan citra (*near-duplicate*).

> **Ruang lingkup:** A–I dan K–Y (24 kelas). Huruf J dan Z tidak termasuk karena melibatkan gerakan dinamis. Proyek ini mengklasifikasikan citra alfabet statis, bukan menerjemahkan bahasa isyarat secara penuh.

## Hasil eksperimen

Model dengan hasil terbaik pada evaluasi utama S3 adalah **RBF SVM + PCA**.

| Metrik pooled out-of-fold | Hasil |
|---|---:|
| Accuracy | 71,74% |
| Macro precision | 72,66% |
| Macro recall | 71,74% |
| Macro F1-score | 71,84% |
| Mean macro F1 antar-fold | 71,47% ± 2,25% |

### Perbandingan model pada S3

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Dummy Classifier | 2,85% | 0,98% |
| KNN | 65,21% | 65,43% |
| Linear SVM | 65,28% | 65,71% |
| RBF SVM | 71,60% | 71,68% |
| **RBF SVM + PCA** | **71,74%** | **71,84%** |

Angka tersebut merupakan hasil prediksi *out-of-fold* dari lima fold pada 1.440 citra. PCA dipilih terutama untuk efisiensi representasi fitur; selisih skor terhadap RBF SVM tanpa PCA kecil dan tidak boleh ditafsirkan sebagai peningkatan yang signifikan secara statistik.

## Dataset

Dataset utama berasal dari Mendeley Data:

- **Judul:** *SIBI Indonesian Sign Language Alphabet Image Dataset for Hand Gesture Recognition*
- **Penulis:** Anik Nur Handayani dan Desi Fatkhi Azizah
- **Versi:** 1 (2026)
- **DOI:** [10.17632/xdn2gj38xf.1](https://doi.org/10.17632/xdn2gj38xf.1)
- **Lisensi:** CC BY 4.0
- **Subset:** `Mono_Background`
- **Jumlah:** 1.440 citra, 24 kelas, 60 citra per kelas
- **Format:** JPG
- **Resolusi sumber:** 3000 × 3000, 250 × 250, dan 150 × 150 piksel

Integritas berkas lokal telah diperiksa terhadap manifest resmi menggunakan SHA-256; seluruh 1.440 citra cocok.

Dataset tidak menyediakan identitas penutur. Karena seluruh `signer_id` bernilai `unknown`, penelitian ini **tidak melakukan dan tidak mengklaim evaluasi lintas penutur (cross-signer/LOSO)**. Pembagian berkelompok pada S3 mengendalikan kelompok citra yang mirip, bukan kelompok penutur.

Dataset Kaggle `alvinbintang/sibi-dataset` pernah ditinjau sebagai alternatif, tetapi **tidak digunakan** dalam eksperimen utama.

**Sitasi dataset:**

> Handayani, A. N., & Azizah, D. F. (2026). *SIBI Indonesian Sign Language Alphabet Image Dataset for Hand Gesture Recognition* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/xdn2gj38xf.1

## Metode

### Preprocessing dan HOG

| Parameter | Konfigurasi |
|---|---|
| Ukuran citra masukan | 64 × 64 piksel |
| Grayscale | Ya |
| Orientations | 9 |
| Pixels per cell | 8 × 8 |
| Cells per block | 2 × 2 |
| Block normalization | L2-Hys |
| Jumlah fitur | 1.764 |

Latar belakang hijau dipertahankan pada preprocessing utama. Fitur HOG diekstraksi dari citra grayscale.

### Model

Lima model dibandingkan:

1. Dummy Classifier sebagai baseline.
2. K-Nearest Neighbors (KNN).
3. Linear SVM.
4. RBF SVM.
5. RBF SVM dengan PCA 95%.

StandardScaler dan PCA (bila digunakan) di-fit hanya pada bagian training setiap fold.

### Protokol evaluasi

Eksperimen menggunakan lima fold dan seed 42.

| Skema | Pembagian | Peran |
|---|---|---|
| **S3** | Grouped stratified 5-fold; kelompok near-duplicate tidak dipisah antara train dan validation | Evaluasi utama |
| S1 | StratifiedKFold 5-fold tanpa pengelompokan kemiripan | Pembanding tambahan; berisiko mengalami near-duplicate leakage |

S3 dibuat menggunakan algoritma greedy grouped-stratified khusus pada proyek ini, bukan implementasi langsung `StratifiedGroupKFold` dari scikit-learn. Kelompok dibentuk dari pasangan temporal duplikat dan pasangan citra serupa yang lolos pemeriksaan kuantitatif. Empat pasangan lintas kelas prioritas tinggi juga diperlakukan sebagai batas pengelompokan konservatif; pasangan tersebut belum dipastikan sebagai duplikat secara visual.

### Posisi terhadap penelitian terdahulu

Penelitian terdahulu tentang HOG-SVM, klasifikasi alfabet SIBI/ASL, dan evaluasi lintas penutur digunakan sebagai landasan serta pembanding metodologis. Hasil dari penelitian dengan dataset, jumlah penutur, dan protokol evaluasi berbeda tidak dibandingkan sebagai angka yang setara secara langsung.

Literatur tentang evaluasi lintas penutur memberi konteks bahwa performa dapat berubah ketika model diuji pada penutur yang tidak dijumpai saat pelatihan. Namun, karena dataset penelitian ini tidak menyediakan identitas penutur, temuan tersebut dibahas sebagai konteks literatur dan bukan sebagai hasil eksperimen penelitian ini.

## Analisis kesalahan

Kesalahan yang sering muncul melibatkan alfabet dengan bentuk tangan yang mirip, antara lain:

| Label sebenarnya → prediksi | Jumlah |
|---|---:|
| M → N | 24 |
| V → W | 21 |
| W → V | 16 |
| N → M | 12 |
| Q → P | 12 |

Jumlah tersebut merupakan hitungan arah kesalahan dari prediksi out-of-fold model RBF SVM + PCA pada S3. Kemiripan bentuk dan hilangnya detail saat citra direduksi menjadi 64 × 64 piksel merupakan kemungkinan faktor; hal ini tidak membuktikan penyebab tunggal kesalahan.

## Instalasi

Persyaratan: Python 3.11 atau lebih baru. Python 3.12 digunakan dalam lingkungan eksperimen.

```bash
git clone https://github.com/aidilprmdta/sibi-asl-hog-svm.git
cd sibi-asl-hog-svm

python -m venv .venv
```

Aktifkan virtual environment:

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS**
```bash
source .venv/bin/activate
```

Instal dependensi proyek dan perangkat pengujian:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Menyiapkan dataset

1. Unduh dataset dari [Mendeley Data](https://doi.org/10.17632/xdn2gj38xf.1).
2. Ekstrak dataset dan temukan folder `Mono_Background`.
3. Buat manifest lokal:

**Windows PowerShell**
```powershell
python scripts\prepare_sibi_dataset.py --input "<folder_dataset>" --output manifests\manifest_sibi2.csv
```

**Linux/macOS**
```bash
python scripts/prepare_sibi_dataset.py --input "<folder_dataset>" --output manifests/manifest_sibi2.csv
```

Manifest eksperimen utama adalah `manifests/manifest_sibi2.csv`. Dataset mentah tidak disimpan di repository. Pastikan path pada manifest sesuai dengan lokasi citra di komputer yang menjalankan eksperimen.

## Reproduksibilitas

Konfigurasi HOG dan preprocessing utama berada di `configs/default.yaml`. Cache fitur, pembagian fold, dan hasil eksperimen disimpan sebagai artefak lokal dan tidak seluruhnya dilacak Git.

Ekstraksi fitur HOG:

```bash
python scripts/extract_hog_stage3.py \
  --manifest manifests/manifest_sibi2.csv \
  --config configs/default.yaml \
  --output data/processed/hog_features
```

Skrip eksperimen tahap lanjut menggunakan cache fitur dan artefak pembagian fold yang dihasilkan pada tahapan audit/pembentukan fold. Contohnya, `scripts/run_stage4_experiments.py` membaca:

- `data/processed/hog_features/hog_64_890252690d82_X.npy`
- `data/processed/hog_features/hog_64_890252690d82_y.npy`
- `artifacts/reports/sibi2_stage35_fold_assignments.json`

Berkas-berkas tersebut tidak disediakan sebagai bagian dari clone repository. Karena itu, menjalankan skrip tahap lanjut memerlukan artefak eksperimen yang sesuai; ekstraksi fitur saja belum cukup untuk mereproduksi hasil tabel di atas. Jangan membuat atau mengganti assignment fold tanpa mendokumentasikan ulang protokolnya.

## Pengujian

Jalankan pengujian otomatis:

```bash
python -m pytest -q
```

Atau gunakan target Makefile:

```bash
make test
```

## Komponen tambahan

Repository juga memuat prototipe pendukung:

- REST API untuk prediksi citra.
- Demo webcam.
- Integrasi MediaPipe untuk deteksi tangan.
- Demo teks-ke-suara.
- Antarmuka demo Streamlit.

Komponen tersebut merupakan fitur demonstrasi tambahan. Metrik penelitian di atas berasal dari evaluasi klasifikasi citra statis, bukan pengujian sistem real-time atau penerjemahan bahasa isyarat secara utuh.

## Struktur repository

```text
.
├── configs/       # Konfigurasi preprocessing dan HOG
├── data/          # Data lokal dan cache; tidak seluruhnya dilacak Git
├── docs/          # Dokumen akademis
├── manifests/     # Manifest dataset
├── scripts/       # Audit dataset dan eksperimen
├── src/           # Implementasi pipeline, API, dan demo
├── tests/         # Pengujian otomatis
├── DATASETS.md    # Asal-usul dan keterbatasan dataset
├── Makefile
├── pyproject.toml
└── README.md
```

## Keterbatasan

1. Identitas penutur tidak tersedia; generalisasi lintas penutur belum diuji.
2. Dataset utama menggunakan latar belakang yang relatif seragam.
3. Resolusi HOG 64 × 64 berpotensi menghilangkan detail posisi jari.
4. Hasil yang dilaporkan terbatas pada 24 alfabet statis.
5. Empat pasangan lintas kelas prioritas tinggi merupakan pengelompokan konservatif dan masih memerlukan pemeriksaan visual.
6. Hasil dari dataset ini tidak otomatis mewakili performa pada penutur, kondisi pencahayaan, latar, atau perangkat kamera yang berbeda.

## Pengembangan berikutnya

- Mengumpulkan citra dari beberapa penutur dengan identitas penutur yang dianonimkan untuk evaluasi cross-signer/LOSO.
- Menguji variasi latar belakang, pencahayaan, dan perangkat kamera.
- Mengevaluasi resolusi serta konfigurasi HOG yang berbeda.
- Melakukan tuning hyperparameter dengan validasi bersarang atau prosedur yang mencegah kebocoran antar-fold.
- Memeriksa secara visual pasangan lintas kelas yang digunakan sebagai batas pengelompokan.

## Dokumentasi

- [Informasi dataset](DATASETS.md)
- [Dokumentasi manifest](manifests/README.md)
- [Laporan akademis](docs/LAPORAN_AKADEMIS.md)

## Penggunaan AI

AI digunakan sebagai alat bantu dalam eksplorasi literatur/dataset, audit kualitas data, pengembangan dan pemeriksaan skrip, serta penyusunan dokumentasi. Keputusan metodologis dan interpretasi hasil tetap perlu ditinjau berdasarkan sumber dan artefak penelitian. Rincian penggunaan AI dicatat pada laporan akademis.

## Lisensi

Dataset Mendeley Data menggunakan lisensi CC BY 4.0. Lisensi dataset tidak otomatis menentukan lisensi kode proyek. Ketentuan penggunaan kode mengikuti file `LICENSE` di repository.

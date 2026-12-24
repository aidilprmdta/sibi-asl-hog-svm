# Klasifikasi Alfabet Statis SIBI dengan HOG dan SVM

## 1. Pendahuluan

Bahasa Isyarat Indonesia (SIBI) dan American Sign Language (ASL) memiliki
24 huruf alfabet statis (A–I dan K–Y; huruf J dan Z melibatkan gerakan
dinamis sehingga tidak termasuk). Penelitian ini membangun sistem
pengenalan huruf isyarat statis dari citra tangan menggunakan fitur
Histogram of Oriented Gradients (HOG) dan klasifikasi Support Vector
Machine (SVM), dengan pembanding DummyClassifier dan KNN.

Penelitian dijalankan pada dataset SIBI 1.440 gambar dengan protokol
evaluasi yang mengontrol near-duplicate antar gambar agar skor tidak
terpengaruh kebocoran data.

## 2. Rumusan Masalah dan Tujuan

**Rumusan masalah**: seberapa akurat model HOG+SVM mengenali 24 huruf
statik SIBI dari citra, dengan evaluasi yang tidak menghitung
near-duplicate sebagai keuntungan palsu?

**Tujuan**:

1. Mengekstrak fitur HOG dari citra tangan 64×64.
2. Membandingkan lima model: DummyClassifier, KNN, Linear SVM, RBF SVM,
   dan RBF SVM dengan PCA.
3. Menggunakan protokol cross-validation yang konservatif terhadap
   near-duplicate (S3) sebagai evaluasi utama, dan StratifiedKFold (S1)
   hanya sebagai pembanding.
4. Menganalisis pola kesalahan antar kelas.

## 3. Landasan Teori

**HOG (Histogram of Oriented Gradients)** — Dalal & Triggs (2005).
Citra dibagi menjadi sel 8×8 piksel; tiap sel menghasilkan histogram
9 orientasi gradien. Blok 2×2 sel dinormalisasi L2-Hys. Untuk citra
64×64: (64/8−1)² blok × 2×2 sel × 9 orientasi = 1764 dimensi.

**PCA (Principal Component Analysis)** — reduksi dimensi linear dengan
mempertahankan komponen yang menjelaskan varians terbesar. Dipakai di
dalam pipeline dengan target explained variance 95%.

**KNN (K-Nearest Neighbors)** — klasifikasi berdasarkan tetangga
terdekat. Dipakai k=5, bobot distance, jarak Euclidean.

**SVM (Support Vector Machine)** — mencari hyperplane pemisah dengan
margin maksimum. Kernel linear dan RBF dipakai; RBF memerlukan
parameter C dan gamma. SVC dengan `probability=True` menghasilkan
probabilitas melalui Platt scaling (internal 5-fold CV di training fold).

## 4. Dataset dan Lisensi

- Sumber: Mendeley Data, "SIBI Indonesian Sign Language Alphabet Image
  Dataset" #2, DOI [10.17632/xdn2gj38xf.1](https://doi.org/10.17632/xdn2gj38xf.1)
  (versi 1, 2026).
- Penulis: Anik Nur Handayani, Desi Fatkhi Azizah.
- Lisensi: CC BY 4.0.
- Integritas: 1.440 dari 1.440 gambar cocok dengan manifest resmi Mendeley
  (SHA-256).
- 1.440 gambar, 24 kelas (A–I, K–Y), 60 gambar per kelas.
- Format JPG, resolusi 900×900, latar belakang hijau polos (Mono_Background).
- Manifest: `manifests/manifest_sibi2.csv` (kolom path, label, signer_id,
  dataset).
- `signer_id = unknown` untuk seluruh gambar — identitas penutur tidak
  tersedia, sehingga evaluasi lintas penutur tidak dapat dilakukan.
- Sitasi APA 7:

  > Handayani, A. N., & Azizah, D. F. (2026). *SIBI Indonesian Sign Language
  > Alphabet Image Dataset* (Version 1) [Data set]. Mendeley Data.
  > https://doi.org/10.17632/xdn2gj38xf.1

Catatan: dataset Kaggle `alvinbintang/sibi-dataset` adalah dataset berbeda dan
tidak digunakan dalam eksperimen apa pun pada laporan ini.

## 5. Preprocessing

Konfigurasi dari `configs/default.yaml` (sumber tunggal):

- Resize ke 64×64 (grayscale, pad_to_square dengan BORDER_REPLICATE,
  INTER_AREA untuk mengecilkan).
- `background_mode = none` — latar hijau tidak dibuang; HOG menerima
  citra apa adanya.
- `use_hsv_skin = false`, `bg_fill = 0`.

Tidak ada augmentasi sebelum split. Gambar asli tidak dimodifikasi.

## 6. Metodologi Pembagian Data

Dua skenario:

**S3 (evaluasi utama)** — StratifiedGroupKFold 5 fold, seed 42.
Group assignment dari **conservative similarity groups**:

- 98 strong same-class near-duplicate edges (didx ≤ 10, mask IoU ≥ 0.85,
  pixel_diff ≤ 8) → 58 connected components.
- 4 pasangan lintas kelas priority-high (IoU ≥ 0.80, pdiff ≤ 8) sebagai
  hubungan konservatif — bukan duplikat terkonfirmasi, label belum
  diverifikasi visual. Tujuannya mencegah pasangan ini terpisah antara
  train dan validation.
- Gambar sisanya menjadi singleton.
- Total 1.353 grup (60 komponen multi-gambar + 1.293 singleton).

S3 menjamin tidak ada group_id yang muncul di train dan validation pada
fold yang sama.

**S1 (pembanding)** — StratifiedKFold 5 fold, seed 42. Tidak
mengontrol grup, sehingga **rentan leakage**; hanya untuk melihat efek
strategi pembagian data, bukan estimasi generalisasi utama.

## 7. Ekstraksi Fitur

- Cache HOG: `data/processed/hog_features/hog_64_890252690d82_X.npy`
  (1440×1764 float32), dibuat deterministik dari gambar asli.
- Ekstraksi 20,95 s (14,55 ms/gambar) di .venv312; 26,7 s (18,5
  ms/gambar) di .venv-compat.
- Cache pada kedua environment **bit-exact identik** (max diff 0.0).
- Fitur tidak mempelajari parameter dari seluruh dataset (HOG tidak
  punya parameter yang di-fit).

## 8. Rancangan Eksperimen

Pipeline: `StandardScaler → [PCA 95%] → classifier`, di-fit **hanya
pada training fold**. Tidak ada tuning hyperparameter.

| Model | Konfigurasi |
|---|---|
| DummyClassifier | strategy=most_frequent, seed 42 |
| KNN | n_neighbors=5, weights=distance, metric=euclidean |
| Linear SVM | LinearSVC, C=1, class_weight=balanced, max_iter=5000 |
| RBF SVM | SVC(kernel=rbf, C=1, gamma=scale, class_weight=balanced, probability=True) |
| RBF SVM + PCA | StandardScaler → PCA(n_components=0.95) → SVC (sama di atas) |

Setiap model dijalankan pada 5 fold S3 (utama) dan RBF SVM juga pada S1
(tambahan). Metrik: accuracy, balanced accuracy, macro precision/recall/
F1, confusion matrix, ROC-AUC macro OvR, PR-AUC macro OvR.

## 9. Hasil dan Evaluasi

**S3 konservatif — pooled out-of-fold (1.440 prediksi):**

| Model | Accuracy | Balanced Acc | Macro P | Macro R | Macro F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Dummy | 0,0285 | 0,0285 | 0,0059 | 0,0285 | 0,0098 | 0,4931 | 0,0413 |
| KNN | 0,6521 | 0,6521 | 0,6722 | 0,6521 | 0,6543 | 0,9453 | 0,7238 |
| Linear SVM | 0,6528 | 0,6528 | 0,6672 | 0,6528 | 0,6571 | — | — |
| RBF SVM | 0,7160 | 0,7160 | 0,7245 | 0,7160 | 0,7168 | 0,9788 | 0,7864 |
| RBF SVM + PCA | 0,7174 | 0,7174 | 0,7266 | 0,7174 | 0,7184 | 0,9796 | 0,7904 |

**Mean ± std antar 5 fold (S3):**

| Model | Accuracy | Macro F1 |
|---|---|---|
| Dummy | 0,0285 ± 0,0033 | 0,0023 ± 0,0003 |
| KNN | 0,6521 ± 0,0289 | 0,6536 ± 0,0274 |
| Linear SVM | 0,6526 ± 0,0233 | 0,6530 ± 0,0240 |
| RBF SVM | 0,7158 ± 0,0198 | 0,7120 ± 0,0195 |
| RBF SVM + PCA | 0,7172 ± 0,0228 | 0,7147 ± 0,0225 |

**Catatan penting:**

- Pooled OOF dihitung dari seluruh 1.440 prediksi validation (setiap
  gambar diprediksi tepat sekali). Mean ± std dihitung dari 5 skor fold.
  Keduanya dilaporkan terpisah; keduanya konsisten.
- ROC-AUC dan PR-AUC SVC dihitung dari `predict_proba` yang dihasilkan
  Platt scaling (internal 5-fold CV di dalam training fold), bukan
  decision function murni — probabilitasnya kalibrasi kasar.
- Linear SVM (LinearSVC) tidak punya predict_proba, sehingga ROC-AUC dan
  PR-AUC tidak dihitung.
- RBF SVM + PCA vs RBF SVM: selisih macro F1 0,0016 (0,7184 vs 0,7168)
  jauh di dalam std antar fold (±0,02) — **bukan peningkatan signifikan**.
  PCA dipilih berdasarkan efisiensi (fit 3,05 s vs 6,72 s per fold;
  dimensi 1764 → 380–381).
- S1 RBF SVM (leaky): pooled accuracy 0,7125, macro F1 0,7133 —
  **pembanding yang rentan leakage**, bukan estimasi generalisasi utama.

**PCA per fold:** 381, 381, 380, 380, 381 komponen (rata-rata 380,6),
explained variance 0,9500–0,9502.

**Waktu komputasi (S3, .venv312):** total 280,8 s. Per model:
Dummy 0,2 s; KNN 0,3 s fit / 0,5 s predict; Linear SVM 183,7 s fit;
RBF SVM 33,6 s fit / 2,5 s predict; RBF SVM + PCA 15,2 s fit / 0,6 s
predict.

## 10. Analisis Confusion Matrix

RBF SVM + PCA, pooled OOF (baris = label aktual, kolom = prediksi):

| Pola | Count | Interpretasi |
|---|---|---|
| M → N | 24 | M dan N hanya beda posisi ibu jari di antara jari |
| V → W | 21 | V = 2 jari, W = 3 jari; HOG 64×64 kehilangan detail |
| W → V | 16 | searah (simetris) |
| N → M | 12 | |
| Q → P | 12 | bentuk hampir identik, beda orientasi pergelangan |
| S → E | 11 | keduanya kepalan, posisi jari berbeda |
| E → T | 8 | |
| R → U | 8 | |
| B → F | 7 | |
| P → Q | 7 | |

Kelas H sempurna (60/60). Recall terendah: M (0,467), V (0,467),
S (0,517), T (0,55), W (0,633). Total 407 kesalahan dari 1.440 (28,26%).

Confusion matrix 24×24 lengkap di `artifacts/reports/stage4/stage4_confusion_rbf_svm_pca.json`.

## 11. Pembahasan

1. **DummyClassifier** (accuracy 2,85%) mengonfirmasi baseline acuan
   paling lemah — semua model lain jauh di atasnya.
2. **KNN dan Linear SVM** setara (F1 0,654 vs 0,657). KNN cepat di-fit
   tapi lambat saat predict (0,11 s/fold vs 0,008 s).
3. **RBF SVM** terbaik di antara model tanpa PCA (F1 0,7168), naik
   0,06 dari linear — kernel RBF menangkap non-linearitas pose tangan.
4. **RBF SVM + PCA** F1 0,7184, setara dengan RBF SVM (selisih tidak
   signifikan) tapi lebih efisien: fit 2,2× lebih cepat, dimensi 4,6×
   lebih kecil. Rekomendasi model utama karena efisiensi, bukan akurasi.
5. **Pola kesalahan** konsisten dengan batas representasi HOG 64×64:
   kelas yang membedakan jumlah/posisi jari halus (M/N, V/W, Q/P)
   paling sering tertukar. Ini keterbatasan fitur, bukan classifier.
6. **S1 vs S3**: skor hampir sama (F1 0,7133 vs 0,7168). Ini menunjukkan
   leakage near-duplicate tidak memberi boost besar pada dataset ini
   (near-duplicate hanya 9,8% data), tapi S1 tetap bukan estimasi
   generalisasi yang sah.

**Contoh kesalahan (8, dari pola berbeda):**

| Path | True | Pred | Confidence | Group | Fold |
|---|---|---|---|---|---|
| `...\M\M_102.jpg` | M | N | 0,4038 | SG0587 | 4 |
| `...\V\V_100.jpg` | V | W | 0,5030 | SG1076 | 1 |
| `...\W\W_111.jpg` | W | V | 0,3656 | SG1140 | 0 |
| `...\N\N_11.jpg` | N | M | 0,3627 | SG0643 | 0 |
| `...\Q\Q_0.jpg` | Q | P | 0,6273 | SG0799 | 0 |
| `...\S\S_22.jpg` | S | E | 0,2958 | SG0922 | 4 |
| `...\E\E_10.jpg` | E | T | 0,3362 | SG0222 | 3 |
| `...\B\B_100.jpg` | B | F | 0,2628 | CG001 | 2 |

Confidence = `predict_proba` SVC (Platt scaling, internal 5-fold CV di
training fold) untuk kelas yang diprediksi. Path lengkap:
`C:\Users\ASUS\Aidil\SIBI Indonesian Sign Language Alphabet Image Datas\SIBI Indonesian Sign Language Alphabet Image Datas\SIBI\Mono_Background\<KELAS>\<FILE>`.

## 12. Keterbatasan Penelitian

1. **Tidak ada identitas penutur** — tidak bisa mengklaim generalisasi
   lintas signer. LOSO tidak sah.
2. **Latar belakang hijau polos** — model hanya diuji pada kondisi
   Mono_Background; generalisasi ke latar kompleks tidak diketahui.
3. **Resolusi HOG 64×64** — detail halus jari hilang; kelas M/N, V/W,
   Q/P paling terpengaruh.
4. **Konfigurasi awal tanpa tuning** — C=1, gamma=scale sesuai
   instruksi; grid search (tersedia di config.yaml) tidak dijalankan.
5. **4 pasangan cross-class** masih menunggu keputusan visual; jika
   direlabel, hasil bisa berubah.
6. **Reproducibility**: hasil identik di tiga environment
   (scikit-learn 1.5.2/1.7.2, scikit-image 0.26.0/0.25.2, cv2 5.1/4.11,
   numpy 2.5.5/1.26.4) — HOG cache bit-exact, semua metrik sama.
   Environment utama Tahap 4 (.venv312) memiliki deviasi versi dari
   pyproject (sklearn 1.5.2 vs >=1.7.2; skimage 0.26.0 vs <0.26; numpy
   2.5.5 vs <2); environment compat (.venv-compat) sesuai batas dan
   menghasilkan hasil identik.

## 13. Kesimpulan dan Saran

**Kesimpulan:**

1. HOG + RBF SVM mencapai macro F1 0,7184 (accuracy 0,7174) pada S3
   konservatif 5 fold — evaluasi yang tidak menghitung near-duplicate
   sebagai keuntungan.
2. RBF SVM + PCA direkomendasikan sebagai model utama penelitian karena
   efisiensi (fit 2,2× lebih cepat, dimensi 4,6× lebih kecil) dengan
   akurasi setara RBF SVM tanpa PCA.
3. Kesalahan terkonsentrasi pada pasangan isyarat yang mirip secara
   bentuk (M↔N, V↔W, Q↔P) — konsisten dengan batas representasi HOG
   64×64.

**Saran:**

1. Naikkan resolusi HOG (128×128) atau crop tangan sebelum ekstraksi
   untuk memperbaiki pemisahan M/N, V/W, Q/P.
2. Lakukan grid search C dan gamma pada S3 (bukan validation outer)
   untuk mengeksplorasi ruang hyperparameter.
3. Kumpulkan data dengan identitas penutur untuk evaluasi LOSO.
4. Uji pada latar belakang kompleks untuk mengukur generalisasi.
5. Putuskan keempat pasangan cross-class high-priority secara visual
   (relabel atau pertahankan) sebelum deployment.

## Lampiran A: Log Penggunaan AI

AI (Cline) membantu pada:

- Eksplorasi dan audit dataset (inventarisasi 1.440 gambar, 24 kelas,
  verifikasi path, deteksi near-duplicate Tahap 3.3–3.5).
- Pencarian dataset cadangan (termasuk eksplorasi Kaggle) sebagai opsi
  cadangan; sumber data final eksperimen adalah Mendeley Data SIBI #2
  (DOI 10.17632/xdn2gj38xf.1), bukan dataset Kaggle.
- Penulisan dan eksekusi script eksperimen
  (`scripts/run_stage4_experiments.py`, `save_stage4_oof_proba.py`,
  `analyze_stage4_errors.py`).
- Verifikasi reproducibility lintas environment dan cross-check metrik.
- Penyusunan dokumen laporan ini dari artefak hasil aktual.

Keputusan metodologis (protokol S3 konservatif, konfigurasi model,
struktur eksperimen) berasal dari spesifikasi penelitian yang diberikan
pengguna; AI mengeksekusi, memverifikasi, dan mendokumentasikan. Tidak
ada hasil yang dikarang; semua angka berasal dari file hasil
`artifacts/reports/stage4/` dan `artifacts/reports/stage4_reproducibility/`.

## Lampiran B: Environment dan Reproducibility

| | Tahap 4 (.venv312) | Repro (.venv) | Compat (.venv-compat) |
|---|---|---|---|
| Python | 3.12.10 | 3.12.10 | 3.12.10 |
| scikit-learn | 1.5.2 | 1.5.2 | **1.7.2** ✅ |
| scikit-image | 0.26.0 | 0.26.0 | **0.25.2** ✅ |
| opencv-contrib | 5.1.0 (headless) | 4.11.0 | **4.11.0** ✅ |
| numpy | 2.5.5 | 2.5.5 | **1.26.4** ✅ |

Hasil ketiga environment **identik** (pooled metrics, per-fold metrics,
confusion matrix, OOF predictions — max diff 0.00e+00). HOG cache
bit-exact identik (max diff 0.0). `pip check` lulus di `.venv-compat`.

Direktori hasil:

- `artifacts/reports/stage4/` — Tahap 4 asli (.venv312)
- `artifacts/reports/stage4_reproducibility/` — hasil ulang
  (.venv-compat, environment sesuai batas dependensi)
- `artifacts/reports/stage5_backup/` — salinan backup
- `data/processed/hog_features_compat/` — cache HOG hasil ekstraksi
  ulang di environment compat

## Lampiran C: Artefak dan Reproduksi

Reproduksi penuh:

```powershell
cd C:\Users\ASUS\Aidil\sibi-asl-hog-svm
.venv-compat\Scripts\python.exe scripts\extract_hog_stage3.py `
  --manifest manifests\manifest_sibi2.csv `
  --config configs\default.yaml `
  --output data\processed\hog_features_compat
.venv-compat\Scripts\python.exe scripts\run_stage4_experiments.py
.venv-compat\Scripts\python.exe scripts\save_stage4_oof_proba.py
.venv-compat\Scripts\python.exe scripts\analyze_stage4_errors.py
```

Seed 42, 5 fold, assignment `sibi2_stage35_fold_assignments.json`.

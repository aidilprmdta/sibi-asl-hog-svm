---
name: sibi-hogsvm-pipeline
description: Mengimplementasikan pipeline klasifikasi alfabet isyarat SIBI/ASL dengan fitur HOG dan SVM RBF multikelas (praproses, ekstraksi HOG, grid search C/gamma, pipeline tanpa kebocoran data, penyimpanan model). Gunakan skill ini setiap kali pengguna meminta kode training/inferensi HOG, SVM, scikit-image hog, GridSearchCV, parameter HOG, ablasi HOG, atau "buatkan model klasifikasi huruf isyarat", walaupun tidak menyebut kata "pipeline".
---

# SIBI HOG-SVM Pipeline

## Spesifikasi default (dari Dalal & Triggs 2005 dan Hsu & Lin 2002)
- Praproses: grayscale → pad ke persegi (BORDER_REPLICATE) → resize 64×64 (INTER_AREA). RGBA digabung ke latar putih.
- HOG (`skimage.feature.hog`): 9 bin tak bertanda (0–180°), sel 8×8, blok 2×2, `L2-Hys`, gradien [−1,0,1] tanpa smoothing. Panjang vektor 64×64 = **1764** (128×128 = 8100). Jadikan ini tes.
- Klasifier: `Pipeline([StandardScaler, SVC(kernel="rbf")])`. `SVC` memakai one-vs-one secara internal.
- Grid: C ∈ {2^-2 … 2^10}, gamma ∈ {2^-12 … 2^-2} (langkah 2 pangkat). Perluas hanya bila batas grid terpilih.

## Aturan wajib
1. **Satu fungsi praproses + HOG** dipakai untuk training dan inferensi.
2. **Anti-kebocoran:** scaler di dalam Pipeline; parameter dipilih hanya dari data latih dengan CV berkelompok per penutur (`GroupKFold`); data uji tidak disentuh sampai evaluasi akhir.
3. Grid search dengan `probability=False` (cepat); refit akhir dengan `probability=True` bila butuh skor top-k. Skor = estimasi (Platt), bukan kepastian.
4. Seed tetap di semua tempat; simpan `config.json` (HOG, SVM terbaik, seed, versi pustaka) di samping `model.joblib`.
5. Parameter di YAML, bukan di kode.
6. Jika tangan hanya bagian kecil gambar, beri tahu pengguna: HOG/histogram orientasi butuh tangan dominan (Freeman & Roth 1994). Tawarkan pemotongan tangan (ambang kulit HSV atau detektor tangan) sebagai langkah opsional.

## Alur kerja saat diminta membuat/memodifikasi kode
1. Baca konfigurasi dan struktur repo yang ada; jangan menimpa tanpa memeriksa.
2. Tulis/ubah praproses → HOG → training, dengan unit test panjang vektor dan determinisme.
3. Jalankan tes dan laporkan hasil nyata (jangan mengarang angka akurasi).
4. Untuk ablasi: ubah satu parameter per eksperimen (ukuran sel, jumlah bin, normalisasi blok, ukuran gambar), catat tiap hasil ke `results.csv`.

## Potongan inti
```python
from skimage.feature import hog
vec = hog(gray, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2),
          block_norm="L2-Hys", feature_vector=True)
```
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
pipe = Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="rbf"))])
```

## Jangan
Memilih parameter dengan data uji; melaporkan akurasi random split sebagai hasil utama; menyimpan model/dataset besar ke git; menulis angka versi pustaka dari ingatan (kunci di lockfile).

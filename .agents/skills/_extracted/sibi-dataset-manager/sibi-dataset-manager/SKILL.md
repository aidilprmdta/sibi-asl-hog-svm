---
name: sibi-dataset-manager
description: Mengelola dataset gambar alfabet isyarat SIBI/ASL (termasuk dataset besar ~3 GB) untuk proyek klasifikasi HOG-SVM - struktur folder, manifest.csv, validasi label/duplikat/file hilang, signer_id, subset kecil untuk development, cache fitur, dan keputusan apakah data masuk git. Gunakan skill ini setiap kali pengguna menyebut dataset, manifest, split train/test, ukuran dataset besar, Kaggle SIBI, Massey/NZ ASL, Surrey, DVC, Git LFS, .gitignore data, atau bertanya "dataset dimasukin ke project atau tidak", meskipun tidak menyebut kata "manifest".
---

# SIBI Dataset Manager

## Aturan utama
- **Dataset besar (≥ ratusan MB) TIDAK dimasukkan ke git.** Simpan di `data/raw/` yang masuk `.gitignore`. Yang di-commit hanya: `manifest.csv` (ringan), skrip unduh/ingest, dan dokumen sumber + lisensi.
- Dataset 3 GB jangan diunggah ke chat/project AI. Berikan manifest, 1 folder contoh kecil, dan hasil `report` saja.
- Jangan mengubah file di `data/raw/` (read-only). Semua hasil olahan ke `data/processed/` atau `artifacts/`.

## Struktur
```
data/
  raw/<dataset>/...          # asli, gitignored
  dev_subset/                # subset kecil untuk development
  processed/                 # cache fitur .npy, manifest standar
manifests/manifest_<dataset>.csv   # di-commit
```

## Manifest standar
Kolom wajib: `path,label,signer_id,dataset`. Label hanya 24 huruf statis: A B C D E F G H I K L M N O P Q R S T U V W X Y (J dan Z dinamis, dikecualikan).

## Alur kerja
1. **Inventaris:** hitung gambar per kelas, resolusi unik, format, dan apakah ada identitas penutur. Laporkan ringkas.
2. **Cek `signer_id`:** jika dataset tidak punya identitas penutur, JANGAN membuat penutur palsu. Hentikan dan beri tahu pengguna bahwa uji lintas penutur tidak bisa dilakukan; tawarkan: (a) rekaman tambahan beberapa penutur, (b) evaluasi lintas dataset sebagai pengganti, (c) laporkan keterbatasan.
3. **Bangun manifest** dengan path relatif. Validasi (gagal dengan pesan menyebut baris): label di luar 24 kelas, path ganda, file tidak ada, gambar tidak terbaca, label kosong.
4. **Duplikat:** periksa duplikat isi (hash file) lintas split agar tidak bocor ke data uji.
5. **Subset dev:** ambil stratified ~5–10% per kelas (dan per penutur bila ada) dengan seed tetap, untuk iterasi cepat. Eksperimen final memakai data penuh.
6. **Cache fitur:** hitung HOG sekali dan simpan `.npy` (satu vektor per gambar, mis. 1764 float32 untuk 64×64). Ini jauh lebih kecil dari gambar mentah dan mempercepat grid search. Simpan hash konfigurasi HOG di nama berkas agar cache tidak usang.
7. **Lisensi/sumber:** catat sumber, lisensi, jumlah penutur, dan jumlah gambar di `DATASETS.md`.

## Versi data (opsional)
- Hanya jika perlu melacak versi: DVC dengan remote (Google Drive/S3/disk bersama). Git LFS biasanya terbatas kuotanya; periksa kebijakan layanan sebelum dipakai.
- Alternatif paling sederhana: skrip `scripts/download_data.md` berisi tautan dan checksum.

## Yang dilaporkan ke pengguna
Tabel jumlah gambar per kelas/penutur, daftar masalah manifest, dan keputusan penyimpanan data. Jangan menyatakan dataset "bersih" bila belum divalidasi.

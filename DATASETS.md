# Dataset

## Inventaris saat ini

Dataset SIBI lokal berasal dari Mendeley Data
"SIBI Indonesian Sign Language Alphabet Image Dataset" #2,
DOI [10.17632/xdn2gj38xf.1](https://doi.org/10.17632/xdn2gj38xf.1)
(versi 1, 2026), penulis Anik Nur Handayani dan Desi Fatkhi Azizah.

- Gambar: 1440
- Kelas: 24 huruf statis (A-Y tanpa J dan Z)
- Format: JPG
- Resolusi: 3000×3000, 250×250, dan 150×150
- Gambar per kelas: 60
- Identitas penutur: tidak tersedia
- Duplikat isi terdeteksi: 0 pada inventaris awal
- Integritas: 1.440/1.440 gambar cocok SHA-256 manifest resmi Mendeley
- Lisensi: CC BY 4.0

## Sumber alternatif (tidak digunakan)

Dataset Kaggle `alvinbintang/sibi-dataset` adalah dataset berbeda dan
tidak digunakan dalam eksperimen. `scripts/download_kaggle_dataset.py`
adalah downloader opsional untuk dataset alternatif tersebut, bukan
sumber data eksperimen utama.

## Keterbatasan evaluasi

Semua baris manifest memakai `signer_id=unknown`. Karena identitas penutur
tidak tersedia, evaluasi LOSO tidak sah untuk klaim lintas penutur. Klaim
hasil akhir harus memakai lintas dataset atau data rekaman tambahan yang
memiliki identitas penutur.

Dataset besar, model, cache, dan hasil olahan tidak masuk git. Manifest ringan
tetap dipertahankan agar jalur eksperimen dapat direproduksi.

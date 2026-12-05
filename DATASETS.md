# Dataset

## Inventaris saat ini

Dataset SIBI lokal berasal dari cache KaggleHub
`alvinbintang/sibi-dataset` versi 1.

- Gambar: 5280
- Kelas: 24 huruf statis (A-Y tanpa J dan Z)
- Format: JPG
- Resolusi: 3000×3000, 250×250, dan 150×150
- Gambar per kelas: 220
- Identitas penutur: tidak tersedia
- Duplikat isi terdeteksi: 0 pada inventaris awal

## Keterbatasan evaluasi

Semua baris manifest memakai `signer_id=unknown`. Karena identitas penutur
tidak tersedia, evaluasi LOSO tidak sah untuk klaim lintas penutur. Klaim
hasil akhir harus memakai lintas dataset atau data rekaman tambahan yang
memiliki identitas penutur.

Dataset besar, model, cache, dan hasil olahan tidak masuk git. Manifest ringan
tetap dipertahankan agar jalur eksperimen dapat direproduksi.

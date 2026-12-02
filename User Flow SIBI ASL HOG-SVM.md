# User Flow: SIBI/ASL HOG-SVM

Dokumen ini menjelaskan alur tiga pengguna utama, layar demo, serta penanganan keadaan khusus. Diagram alur ada di bagian akhir. Rujukan: PRD (bagian 5 dan 13), API Contract, Scenario Fixtures (U-01 sampai U-05).

## 1. Aktor dan Tujuan

| Aktor | Tujuan | Antarmuka |
| --- | --- | --- |
| Peneliti/mahasiswa | Menjalankan eksperimen yang dapat direproduksi dan membandingkan skenario evaluasi | CLI dan notebook |
| Pembelajar/guru | Mencoba isyarat huruf dengan webcam dan melihat prediksi | Demo web (Streamlit) |
| Pengembang | Mengintegrasikan prediksi ke aplikasi lain | REST API |

## 2. Flow A: Peneliti (eksperimen end-to-end)

1. Menyiapkan lingkungan (`make setup`) dan menaruh dataset di `data/raw/`.
2. Menyiapkan manifest dengan kolom `path,label,signer_id,dataset`.
3. Menjalankan `ingest`. Sistem memvalidasi manifest. Jika ada label terlarang (J/Z), path ganda, atau file hilang, proses berhenti dengan pesan yang menunjuk barisnya, lalu peneliti memperbaiki manifest dan mengulang.
4. Mengatur konfigurasi (`configs/default.yaml`): ukuran gambar, parameter HOG, grid SVM.
5. Menjalankan `train`. Sistem melakukan grid search dengan CV berkelompok, melatih ulang model akhir, dan menyimpan model beserta metrik.
6. Menjalankan `eval` untuk skenario `random`, `loso`, dan `cross`.
7. Menjalankan `report`. Sistem menghasilkan tabel metrik dan confusion matrix.
8. Menganalisis huruf yang sering tertukar; mengubah konfigurasi untuk ablasi dan kembali ke langkah 5 bila perlu.
9. Menyimpan hasil akhir (`results.csv`) untuk laporan.

## 3. Flow B: Pembelajar (demo webcam)

1. Membuka demo. Layar menampilkan petunjuk singkat: posisikan tangan menghadap kamera, tangan besar dan jelas di tengah bingkai, latar polos bila bisa.
2. Sistem meminta izin kamera.
   - **Izin diberikan:** pratinjau kamera tampil.
   - **Izin ditolak:** tampil pesan penjelasan dan pilihan **Unggah gambar** sebagai alternatif.
3. Pengguna membentuk isyarat huruf dan menekan **Ambil gambar** (atau memilih berkas).
4. Sistem mengirim gambar ke API.
5. Hasil tampil: huruf prediksi besar, top-3 dengan skor, dan peringatan bila skor tertinggi di bawah ambang ("Tidak yakin, coba posisi tangan lebih dekat dan latar lebih polos").
6. Pengguna dapat memilih **Coba lagi**, atau (untuk mode belajar) memilih huruf target dan melihat apakah prediksi cocok.
7. Bila API tidak tersedia: tampil pesan "Layanan tidak tersedia" dengan tombol **Coba lagi**; layar tidak kosong.

## 4. Flow C: Pengembang (integrasi API)

1. Menjalankan layanan (`make serve`) dan membuka dokumentasi OpenAPI di `/docs`.
2. Memanggil `GET /health` untuk memastikan model termuat.
3. Memanggil `GET /v1/labels` dan `GET /v1/models` untuk mengetahui label dan model yang tersedia.
4. Memanggil `POST /v1/predict` dengan gambar.
5. Menangani respons: sukses memakai `prediction` dan `top_k`; error dipetakan lewat `error.code` (lihat API Contract).

## 5. Spesifikasi Layar Demo

| Layar | Elemen | Perilaku |
| --- | --- | --- |
| L1 Kamera | Petunjuk 3 baris, pratinjau kamera, tombol Ambil gambar, tautan Unggah gambar | Tombol nonaktif sampai kamera siap |
| L2 Hasil | Gambar yang dikirim, huruf prediksi besar, daftar top-3 dengan batang skor, tombol Coba lagi | Skor ditampilkan sebagai estimasi, bukan kepastian |
| L3 Error | Pesan ringkas dalam bahasa sederhana, tombol Coba lagi | Tidak menampilkan jejak teknis |

Pedoman tampilan: kontras tinggi, teks besar, tidak bergantung pada suara; semua informasi penting tersedia sebagai teks.

## 6. Keadaan Khusus dan Penanganan

| Keadaan | Pemicu | Perilaku sistem |
| --- | --- | --- |
| Izin kamera ditolak | Pengguna menolak | Pesan penjelasan dan opsi unggah gambar |
| Gambar bukan gambar / rusak | Unggahan salah | Pesan sederhana (dari `INVALID_IMAGE` atau `UNSUPPORTED_MEDIA_TYPE`) |
| Gambar terlalu besar | > 5 MB | Pesan batas ukuran (dari `IMAGE_TOO_LARGE`) |
| Skor rendah | Skor tertinggi di bawah ambang | Tandai "tidak yakin", tampilkan kandidat |
| Tangan kecil di bingkai | Tangan hanya sebagian kecil gambar | Saran dekatkan tangan (HOG bekerja baik bila tangan dominan di gambar) |
| API mati | Gagal terhubung | Pesan "Layanan tidak tersedia" dan Coba lagi |
| Model belum termuat | `MODEL_NOT_LOADED` | Pesan layanan sedang disiapkan |
| Huruf J atau Z | Pengguna mencoba isyarat bergerak | Catatan di petunjuk: huruf J dan Z belum didukung |

## 7. Kriteria Alur Berhasil

- Pembelajar dapat mencapai hasil prediksi dalam ≤ 3 langkah dari membuka demo.
- Peneliti dapat mengulang seluruh eksperimen dari nol hanya dengan perintah di README.
- Pengembang dapat memanggil prediksi pertama dalam < 10 menit memakai contoh curl di API Contract.
- Setiap keadaan di bagian 6 punya pesan yang dapat dipahami non-teknis.

## 8. Diagram Alur

### Flow B: Pembelajar (demo webcam)

&#91;embedded content: Flow B pembelajar · 4 keputusan, jalur cadangan tiap kegagalan\]

Setiap kegagalan (izin kamera, API, skor rendah) punya jalur lanjutan, sehingga pembelajar tidak berakhir di layar kosong.

### Flow A: Peneliti (eksperimen end-to-end)

&#91;embedded content: Flow A peneliti · 2 keputusan, 1 loop ablasi\]

Peneliti memperbaiki manifest sampai valid, lalu mengulang pelatihan lewat ablasi sampai hasil akhir disimpan di `results.csv`. Flow C (Pengembang) berupa urutan linear dan sudah lengkap pada bagian 4.

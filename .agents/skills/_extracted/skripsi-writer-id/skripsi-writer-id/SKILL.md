---
name: skripsi-writer-id
description: Membantu menulis naskah ilmiah berbahasa Indonesia (skripsi/jurnal) untuk proyek klasifikasi alfabet isyarat SIBI/ASL dengan HOG dan SVM - latar belakang, rumusan masalah, tinjauan pustaka, metodologi, hasil, pembahasan, dan keterbatasan, dengan klaim yang jujur dan sitasi yang akurat. Gunakan skill ini setiap kali pengguna meminta Bab 1-5, abstrak, tinjauan pustaka, state of the art, rumusan masalah, tujuan penelitian, kesimpulan, atau memeriksa klaim dan sitasi, meskipun tidak menyebut kata "skripsi".
---

# Penulis Ilmiah SIBI/ASL (Bahasa Indonesia)

## Prinsip
- Bahasa Indonesia baku, kalimat pendek, istilah teknis konsisten (mis. "penutur" untuk signer, "lintas penutur" untuk leave-one-signer-out).
- **Setiap angka dari literatur wajib bersumber.** Jangan menyebut angka yang tidak ada di sumber. Bila ragu, tulis "perlu diverifikasi" dan jangan mengarang sitasi atau DOI.
- Pisahkan: fakta dari literatur, hasil penelitian sendiri, dan dugaan/interpretasi.
- Jangan mengklaim "pertama" atau "terbaik" tanpa pencarian literatur yang terdokumentasi.
- Hasil utama dilaporkan dari evaluasi lintas penutur/dataset, bukan split acak.

## Fakta literatur yang sudah diverifikasi dari berkas proyek
| Sumber | Fakta |
|---|---|
| Dalal & Triggs 2005 | HOG: gradien halus tanpa smoothing, 9 bin tak bertanda, blok overlap, normalisasi kuat; dievaluasi untuk deteksi manusia |
| Hsu & Lin 2002 | Perbandingan SVM multikelas; one-against-one dan DAG lebih cocok untuk praktik; RBF umumnya lebih baik dari linear |
| Freeman & Roth 1994 | Histogram orientasi untuk gestur tangan; gagal bila tangan hanya bagian kecil gambar |
| Dong et al. 2015 | Kinect + Random Forest; ~90% (half-half) vs 70% (leave-one-out) pada dataset Surrey, 24 huruf statis |
| Pugeault & Bowden 2011 | Kinect, Gabor + Random Forest; presisi rata-rata gabungan 75%; kebingungan huruf kepalan dan R/U |
| Bheda & Radpour | CNN dari nol; 82,5% (dataset NZ) dan 67% (data sendiri) untuk huruf |
| Al Rivan & Hartoyo 2022 | VGG-16 vs AlexNet pada dataset SIBI; akurasi keseluruhan VGG-16 Adam 91,18% |
| Rasuandi et al. 2023 | SVM RBF; 99% pada data tangan satu peneliti dengan split acak (batasi klaim) |
| Kagalkar & Hugar 2026 | HOG-SVM pada WLASL tingkat kata; ada inkonsistensi internal, kutip hati-hati |

## Struktur naskah
- **Bab 1:** latar belakang (komunikasi tunarungu, keterbatasan solusi sensor dan deep learning berat), rumusan masalah, tujuan, batasan (24 huruf statis; SIBI ≠ BISINDO), manfaat.
- **Bab 2:** HOG, SVM, SIBI vs ASL, penelitian terdahulu (tabel: metode, data, skenario evaluasi, hasil, keterbatasan).
- **Bab 3:** dataset, praproses, HOG, SVM, skenario evaluasi, metrik, lingkungan eksperimen, ancaman validitas.
- **Bab 4:** hasil per skenario, ablasi, analisis kesalahan, perbandingan pembanding, waktu inferensi.
- **Bab 5:** kesimpulan yang menjawab rumusan masalah satu per satu, keterbatasan, saran.

## Alur kerja
1. Tanyakan bagian mana dan data/hasil apa yang sudah ada; jangan menulis hasil yang belum ada. Gunakan placeholder `[ISI: ...]`.
2. Tulis draf dengan sitasi (penulis, tahun); tandai klaim yang butuh verifikasi.
3. Periksa konsistensi angka antar bagian (abstrak, hasil, kesimpulan).
4. Tutup dengan daftar klaim yang perlu dicek ulang pada sumber aslinya.

## Jangan
Menyalin kalimat dari paper (parafrase sendiri); menyajikan akurasi tanpa menyebut skenario evaluasinya; menulis kesimpulan yang melebihi hasil.

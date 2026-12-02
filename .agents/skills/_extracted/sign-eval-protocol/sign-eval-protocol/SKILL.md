---
name: sign-eval-protocol
description: Protokol evaluasi jujur untuk klasifikasi isyarat tangan - random split, leave-one-signer-out (LOSO), evaluasi lintas dataset, pemeriksa kebocoran data, metrik (accuracy, macro-F1, top-k, confusion matrix), analisis huruf mirip (A/E/M/N/S/T, R/U), dan format hasil results.csv. Gunakan skill ini setiap kali pengguna meminta evaluasi model, menghitung akurasi, membandingkan hasil, membuat confusion matrix, laporan hasil, membandingkan SIBI vs ASL, atau menafsirkan akurasi tinggi (misal 99%), meskipun tidak menyebut kata "protokol".
---

# Protokol Evaluasi Isyarat

## Mengapa ketat
Literatur menunjukkan akurasi turun besar saat uji lintas penutur/dataset: Dong et al. 2015 melaporkan 90% (half-half) vs 70% (leave-one-out); Bheda & Radpour melaporkan 82,5% pada dataset NZ vs 67% pada data sendiri; Pugeault & Bowden melaporkan rata-rata presisi 75% dengan banyak kebingungan antar huruf berbentuk kepalan. Klaim ~99% dari data satu orang dengan split acak (mis. Rasuandi et al.) tidak dapat dibandingkan langsung.

## Tiga skenario (selalu laporkan semuanya bila datanya memungkinkan)
| Skenario | Cara | Catatan |
|---|---|---|
| `random` | stratified, seed tetap | hanya pembanding, beri label jelas |
| `loso` | LeaveOneGroupOut per `signer_id` | **hasil utama** |
| `cross` | latih dataset A, uji dataset B | uji transfer SIBI↔ASL |

Jika `signer_id` tidak ada: jangan membuat penutur palsu. Katakan LOSO tidak bisa dijalankan dan tawarkan `cross` atau data tambahan.

## Pemeriksa kebocoran (wajib sebelum menghitung metrik)
- Pada `loso`: himpunan `signer_id` train dan test harus saling lepas.
- Tidak ada path atau hash file yang sama di train dan test.
- Scaler/PCA/seleksi parameter hanya di-fit pada data latih.

## Metrik
accuracy, macro-precision/recall/F1, top-3 accuracy, confusion matrix, waktu inferensi (rata-rata dan p95, ms/gambar, dari pengukuran sendiri). Laporkan rata-rata ± simpangan baku per fold/seed.

## Analisis kesalahan
Urutkan pasangan (benar → prediksi) berdasarkan jumlah/persen kesalahan; soroti kelompok huruf mirip (A/E/M/N/S/T, R/U, K/V, dll.) dan apakah top-k memperbaikinya. Jangan menyebut penyebab sebagai fakta tanpa bukti; tulis sebagai dugaan.

## Format hasil
Satu baris per eksperimen di `artifacts/reports/results.csv`: `run_id,dataset,scenario,config_hash,accuracy,macro_f1,top3_accuracy,mean_ms,p95_ms,seed`.

## Uji metrik (sanity)
y_true=[0,0,0,1,1,2,2,2,2], y_pred=[0,0,1,1,1,2,2,0,2] → accuracy 0,7778; macro-F1 0,7746; confusion [[2,1,0],[0,2,0],[1,0,3]]. Gunakan untuk memverifikasi kode metrik.

## Cara melaporkan
Mulai dari hasil `loso`/`cross`, lalu `random`. Sebut keterbatasan (jumlah penutur, latar, resolusi). Jangan memakai kata "state-of-the-art" tanpa perbandingan pada protokol yang sama.

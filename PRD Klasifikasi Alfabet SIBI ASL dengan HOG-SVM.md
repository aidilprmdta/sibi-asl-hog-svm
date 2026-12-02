# PRD: Klasifikasi Alfabet Bahasa Isyarat SIBI/ASL dengan HOG dan SVM

**Versi:** 0.1 (draf) · **Jenis:** proyek penelitian terapan/skripsi · **Status:** perlu ditinjau

*Catatan: angka target di dokumen ini adalah hipotesis awal berdasarkan literatur yang diunggah, bukan hasil terukur. Sesuaikan setelah eksperimen pendahuluan.*

## 1. Ringkasan

Sistem pengenalan alfabet isyarat statis (SIBI dan ASL) memakai fitur HOG dan klasifier SVM RBF multikelas. Sistem ringan, berjalan di CPU/webcam biasa, dan dievaluasi secara ketat lintas penutur serta lintas dataset.

## 2. Problem Statement

Penyandang tunarungu/tunawicara sulit berkomunikasi dengan masyarakat umum karena juru bahasa mahal dan tidak selalu tersedia. Solusi berbasis sensor (sarung tangan, Kinect) mahal, sedangkan model deep learning butuh data dan komputasi besar. Selain itu, banyak penelitian melaporkan akurasi tinggi dari *random split* yang turun tajam saat diuji pada penutur atau dataset berbeda (mis. Dong et al.: 90% half-half vs 70% leave-one-out; Bheda & Radpour: 82,5% vs 67%).

## 3. Goals

| # | Goal | Target (hipotesis) | Cara ukur |
| --- | --- | --- | --- |
| G1 | Akurasi klasifikasi 24 huruf statis | ≥ 90% pada split acak | Accuracy, macro-F1 |
| G2 | Generalisasi lintas penutur | ≥ 70% pada *leave-one-signer-out* | Akurasi per penutur, rata-rata |
| G3 | Efisiensi | Inferensi < 50 ms/frame di CPU laptop biasa | Benchmark waktu |
| G4 | Analisis huruf mirip | Daftar pasangan huruf tertukar + efek *top-k* | Confusion matrix, top-3 accuracy |
| G5 | Perbandingan SIBI vs ASL | Hasil uji transfer (latih ASL, uji SIBI dan sebaliknya) | Tabel akurasi lintas dataset |

## 4. Non-Goals

- **Huruf dinamis J dan Z:** butuh modelling gerakan; fokus 24 huruf statis seperti Dong dan Pugeault.
- **Kata/kalimat isyarat (WLASL, dsb.):** masalah berbeda dan lebih besar.
- **BISINDO:** dua tangan dan berbeda sistem dengan SIBI.
- **Aplikasi mobile produksi:** v1 hanya prototipe demo webcam.
- **Melatih CNN dari nol sebagai kontribusi utama:** CNN hanya pembanding.

## 5. Target Pengguna dan User Stories

**Peneliti/mahasiswa (pengguna utama v1)**

- Sebagai peneliti, saya ingin menjalankan pipeline HOG-SVM dengan parameter yang bisa diatur agar eksperimen bisa direproduksi.
- Sebagai peneliti, saya ingin evaluasi lintas penutur otomatis agar klaim akurasi tidak bias.

**Pembelajar SIBI/ASL, siswa SLB, guru**

- Sebagai pembelajar, saya ingin menunjukkan huruf ke webcam dan melihat prediksi beserta tingkat keyakinannya agar tahu apakah isyarat saya benar.
- Sebagai guru, saya ingin melihat huruf mana yang sering salah agar bisa fokus latihan.

**Pengembang aksesibilitas**

- Sebagai pengembang, saya ingin model kecil yang bisa dimuat sebagai file agar mudah diintegrasikan ke aplikasi.

## 6. Requirements

### P0 (wajib)

- **R1. Pemuatan dataset:** SIBI (Kaggle, Afkaar), ASL Massey/NZ (Barczak), dan/atau Surrey (Pugeault). *Kriteria:* semua dataset terbaca, label seragam 24 kelas, jumlah per kelas tercatat.
- **R2. Praproses:** grayscale, resize tetap, normalisasi; opsional segmentasi kulit HSV. *Kriteria:* satu fungsi praproses yang sama dipakai untuk training dan inferensi.
- **R3. Ekstraksi HOG:** konfigurasi dasar mengikuti Dalal & Triggs (9 bin 0–180°, sel 8×8, blok 2×2, L2-Hys, gradien \[−1,0,1\]). *Kriteria:* parameter bisa diubah lewat konfigurasi.
- **R4. SVM RBF multikelas:** one-vs-one dengan grid search C dan γ memakai validasi silang. *Kriteria:* parameter terbaik tersimpan; tidak memakai data uji untuk memilih parameter.
- **R5. Skenario evaluasi:** random split, leave-one-signer-out, lintas dataset. *Kriteria:* semua skenario menghasilkan accuracy, precision, recall, F1, confusion matrix.
- **R6. Pembanding:** minimal satu baseline (HOG+KNN) dan satu CNN (VGG-16 atau AlexNet). *Kriteria:* dilatih dan diuji pada split yang sama.
- **R7. Reproduksibilitas:** *random seed*, versi pustaka, dan skrip tercatat di repositori.

### P1 (sebaiknya ada)

- **R8. Ablasi HOG:** variasi ukuran sel, jumlah bin, normalisasi blok.
- **R9. Augmentasi:** rotasi kecil, translasi, flip horizontal (sesuai Bheda).
- **R10. Demo webcam real-time** dengan menampilkan *top-3* prediksi.
- **R11. Analisis kelompok huruf mirip** (A/E/M/N/S/T, R/U) dan efek top-k.

### P2 (masa depan)

- Koreksi kamus (seperti Aspell pada Pugeault) untuk kata utuh.
- Fitur gabungan HOG+LBP.
- Huruf dinamis J/Z.
- Deployment mobile/web.

## 7. Metrik Keberhasilan

**Leading (selama eksperimen):** akurasi validasi silang, waktu inferensi, jumlah pasangan huruf dengan kesalahan > 10%.

**Lagging (akhir proyek):** akurasi leave-one-signer-out, selisih akurasi random split vs lintas penutur (semakin kecil semakin baik), hasil uji transfer SIBI↔ASL, dan kelengkapan laporan/artikel.

Setiap angka dilaporkan dengan rata-rata dan simpangan baku dari beberapa kali jalan (seed berbeda).

## 8. Kebutuhan Skill

| Bidang | Skill yang dibutuhkan | Tingkat |
| --- | --- | --- |
| Computer vision | Gradien, histogram orientasi, konsep HOG, segmentasi warna kulit (HSV) | Menengah |
| Machine learning | SVM (kernel RBF, C, γ), multikelas OvO, validasi silang, grid search | Menengah |
| Metodologi evaluasi | Leave-one-signer-out, hindari *data leakage*, confusion matrix, uji signifikansi sederhana | Menengah |
| Pemrograman | Python, NumPy, OpenCV, scikit-image, scikit-learn, Matplotlib | Menengah |
| Deep learning (pembanding) | Keras/PyTorch dasar, fine-tuning VGG-16/AlexNet | Dasar–menengah |
| Penulisan ilmiah | Tinjauan pustaka, sitasi, pelaporan hasil jujur dan reproduksibel | Menengah |
| Domain bahasa isyarat | Perbedaan SIBI, ASL, dan BISINDO; etika bekerja dengan komunitas tuli | Dasar |
| Opsional | Git, Streamlit/Flask untuk demo | Dasar |

## 9. Kebutuhan Tools dan Sumber Daya

- **Perangkat keras:** laptop CPU biasa cukup untuk HOG-SVM; GPU (atau Google Colab) hanya untuk CNN pembanding; webcam untuk demo.
- **Perangkat lunak:** Python 3.10+, OpenCV, scikit-image, scikit-learn, Jupyter/Colab, Git.
- **Dataset:** SIBI (Kaggle, Afkaar), ASL Massey/NZ (Barczak et al.), Surrey (Pugeault & Bowden). Periksa lisensi, jumlah sampel, dan jumlah penutur sebelum dipakai.
- **Literatur inti:** Dalal & Triggs 2005; Hsu & Lin 2002; Freeman & Roth 1994; Dardas & Georganas 2011; Dong et al. 2015; Pugeault & Bowden 2011; Bheda & Radpour; Al Rivan & Hartoyo 2022; Rasuandi et al. 2023.
- **Etika:** bila merekam data baru, siapkan persetujuan tertulis dari partisipan.

## 10. Rencana Fase dan Timeline (usulan 14 minggu)

| Fase | Minggu | Keluaran |
| --- | --- | --- |
| 1. Kajian pustaka dan penyiapan dataset | 1–3 | Tabel *state of the art*, dataset terstandar 24 kelas |
| 2. Baseline HOG-SVM | 4–6 | Pipeline R1–R4, hasil random split |
| 3. Evaluasi ketat | 7–9 | Hasil leave-one-signer-out, lintas dataset, ablasi HOG |
| 4. Pembanding dan analisis | 10–12 | HOG+KNN, CNN, analisis huruf mirip |
| 5. Demo dan penulisan | 13–14 | Demo webcam, laporan/naskah artikel |

## 11. Risiko dan Mitigasi

| Risiko | Dampak | Mitigasi |
| --- | --- | --- |
| Akurasi turun lintas penutur | Target G2 tidak tercapai | Augmentasi, segmentasi latar, laporkan jujur sebagai temuan |
| Dataset SIBI/ASL tidak seragam (latar, resolusi) | Hasil lintas dataset bias | Normalisasi praproses, laporkan per dataset |
| Huruf mirip tertukar | Akurasi per kelas rendah | Analisis confusion matrix, top-k |
| *Data leakage* (gambar penutur sama di train dan test) | Akurasi terlalu optimistis | Split berdasarkan penutur |
| Klaim akurasi sangat tinggi dari data satu orang | Hasil menyesatkan | Tidak mengutip klaim 99% tanpa catatan keterbatasan |
| Waktu terbatas | Lingkup melebar | Pertahankan non-goals; P1/P2 hanya jika waktu ada |

## 12. Pertanyaan Terbuka

- **(Data)** Apakah dataset SIBI Kaggle mencantumkan identitas penutur? Bila tidak, split lintas penutur tidak bisa dilakukan dan perlu rekaman tambahan. *(Blokir)*
- **(Pembimbing)** Apakah fokus utama SIBI saja, atau SIBI dan ASL? *(Blokir)*
- **(Data)** Lisensi dan izin penggunaan tiap dataset untuk publikasi.
- **(Pembimbing)** Perlukah perbandingan CNN dilatih sendiri atau cukup mengutip hasil Al Rivan?
- **(Teknis)** Perlukah demo real-time masuk v1 atau cukup evaluasi offline?

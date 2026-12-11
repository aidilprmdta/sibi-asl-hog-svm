# PRD: Klasifikasi Alfabet Bahasa Isyarat SIBI/ASL dengan HOG dan SVM

* **Versi:** 0.2 (revisi cakupan demo teks & suara)
* **Jenis:** Proyek Penelitian Terapan / Skripsi
* **Status:** Siap Implementasi / Tinjauan Pembimbing
* **Catatan:** Angka target pada dokumen ini merupakan hipotesis awal berdasarkan tinjauan literatur, bukan hasil terukur. Sesuaikan ambang batas setelah eksperimen pendahuluan (*baseline*).

---

## 1. Ringkasan
Sistem pengenalan alfabet bahasa isyarat statis (**SIBI** dan **ASL** — 24 kelas tanpa J dan Z) menggunakan ekstraksi fitur *Histogram of Oriented Gradients* (**HOG**) dan klasifier *Support Vector Machine* (**SVM**) multikelas dengan kernel RBF. Sistem dirancang ringan agar dapat berjalan secara lokal di CPU dan webcam standar tanpa GPU khusus, dievaluasi secara ketat menggunakan skenario lintas penutur (*leave-one-signer-out*) serta lintas dataset, dan dilengkapi prototipe demo webcam interaktif yang mampu mengonversi gestur huruf maupun rangkaian ejaan (*fingerspelling*) menjadi **teks dan suara (*Text-to-Speech*)** secara *real-time*.

---

## 2. Problem Statement
* Penyandang tunarungu/tunawicara menghadapi hambatan komunikasi dengan masyarakat umum karena keterbatasan akses dan tingginya biaya juru bahasa isyarat.
* Solusi berbasis sensor perangkat keras (sarung tangan sensor, Leap Motion, Kinect) mahal dan sulit diadopsi secara luas, sedangkan model *deep learning* murni membutuhkan dataset sangat besar serta komputasi berat.
* Banyak studi terdahulu melaporkan akurasi sangat tinggi pada pembagian data acak (*random split*), namun mengalami penurunan drastis saat diuji pada penutur atau dataset baru (misalnya Dong et al.: 90% *half-half* vs 70% *leave-one-out*; Bheda & Radpour: 82,5% vs 67%).
* Prototipe klasifikasi huruf sering kali berhenti pada tampilan label visual statis sehingga belum menjembatani komunikasi langsung secara lisan (*audio feedback*) dengan lawan bicara.

---

## 3. Goals

| # | Goal | Target (Hipotesis) | Cara Ukur |
| :--- | :--- | :--- | :--- |
| **G1** | Akurasi klasifikasi 24 huruf statis | $\ge$ 90% pada *random split* | *Accuracy*, *macro-F1* |
| **G2** | Generalisasi lintas penutur | $\ge$ 70% pada *leave-one-signer-out* | Akurasi per penutur, rata-rata $\pm$ simpangan baku |
| **G3** | Efisiensi komputasi | Inferensi < 50 ms/frame di CPU laptop biasa | *Benchmark* waktu pemrosesan |
| **G4** | Analisis huruf mirip | Daftar pasangan huruf tertukar + efek *top-k* | *Confusion matrix*, *top-3 accuracy* |
| **G5** | Perbandingan SIBI vs ASL | Hasil uji transfer (latih ASL, uji SIBI & sebaliknya) | Tabel akurasi lintas dataset |
| **G6** | Interaktivitas prototipe (teks & suara) | Konversi gestur stabil ke teks & audio < 300 ms setelah *dwell time* terpenuhi | Uji fungsional demo webcam (*end-to-end*) |

---

## 4. Non-Goals
* **Huruf dinamis J dan Z:** Membutuhkan pemodelan lintasan gerakan temporal; fokus v1 dibatasi pada 24 huruf statis (mengacu pada Dong et al. dan Pugeault & Bowden).
* **Pengenalan kosa kata/kalimat isyarat dinamis (seperti WLASL):** Merupakan domain pemodelan video sekuensial yang berbeda. Pembentukan kata pada v1 dilakukan melalui pengejaan huruf statis berurutan (*fingerspelling*), bukan pengenalan gestur kata dinamis.
* **BISINDO:** Menggunakan dua tangan yang saling berinteraksi dan memiliki struktur berbeda dari sistem abjad satu tangan SIBI/ASL.
* **Aplikasi mobile/web produksi:** v1 berfokus pada *pipeline* eksperimen Python dan prototipe aplikasi desktop berbasis webcam.
* **Melatih CNN dari nol sebagai kontribusi utama:** Arsitektur CNN (VGG-16/AlexNet) hanya digunakan sebagai model pembanding (*benchmark*).

---

## 5. Target Pengguna dan User Stories

### Peneliti / Mahasiswa (Pengguna Utama v1)
* Sebagai peneliti, saya ingin menjalankan *pipeline* HOG-SVM dengan parameter terpusat pada file konfigurasi agar seluruh eksperimen dapat direproduksi.
* Sebagai peneliti, saya ingin menjalankan evaluasi lintas penutur (*leave-one-signer-out*) secara otomatis tanpa *data leakage* agar klaim akurasi valid dan objektif.

### Penyandang Tunarungu/Tunawicara, Pembelajar SIBI/ASL, Siswa SLB, & Guru
* Sebagai pengguna/penyandang tunawicara, saya ingin huruf yang saya bentuk di depan webcam langsung diucapkan menjadi suara (*letter-to-speech*) atau dirangkai menjadi kata yang dibacakan otomatis (*fingerspelling-to-speech*) agar dapat berkomunikasi langsung dengan lawan bicara.
* Sebagai pembelajar SIBI/ASL, saya ingin menunjukkan isyarat huruf ke webcam dan melihat prediksi beserta tingkat keyakinannya (*confidence score*) agar mengetahui ketepatan posisi jari saya.
* Sebagai guru SLB, saya ingin melihat pasangan huruf mana yang paling sering tertukar agar dapat memfokuskan materi latihan siswa.

### Pengembang Aksesibilitas
* Sebagai pengembang, saya ingin model berukuran kecil yang dapat dimuat sebagai berkas lokal bersama modul audio ringan agar mudah diintegrasikan pada perangkat berspesifikasi rendah.

---

## 6. Requirements

### P0 — Wajib (Inti Penelitian & Evaluasi)
* **R1. Pemuatan & Standardisasi Dataset:** Mendukung pemuatan dataset SIBI (Kaggle, Afkaar), ASL Massey/NZ (Barczak), dan/atau Surrey (Pugeault). Kriteria: hanya memuat 24 kelas huruf statis (A–I, K–Y), penamaan label seragam, jumlah sampel per kelas dan per `signer_id` tercatat rapi.
* **R2. Praproses Deterministik:** Konversi *grayscale*, *resize* ke dimensi tetap (misal $128 \times 128$), normalisasi intensitas, serta opsi segmentasi warna kulit berbasis ruang warna HSV. Kriteria: satu fungsi praproses yang identik digunakan pada tahap *training*, *testing*, dan inferensi webcam.
* **R3. Ekstraksi Fitur HOG:** Konfigurasi dasar mengikuti Dalal & Triggs (9 bin orientasi $0\text{--}180^\circ$, sel $8\times8$, blok $2\times2$, normalisasi L2-Hys, gradien $[-1, 0, 1]$). Kriteria: seluruh parameter dapat diatur melalui berkas `config.yaml`.
* **R4. Klasifier SVM RBF Multikelas:** Skema *one-vs-one* (OvO) dengan pencarian hyperparameter $C$ dan $\gamma$ menggunakan *Grid Search* berbasis validasi silang (*GroupKFold* berdasarkan `signer_id` jika tersedia, atau *StratifiedKFold*). Kriteria: tidak menyentuh data uji selama pemilihan parameter; model terbaik tersimpan beserta *scaler*-nya.
* **R5. Skenario Evaluasi Ketat:** Menjalankan pengujian pada 3 skenario: (1) *Random Split* multi-seed, (2) *Leave-One-Signer-Out* (LOSO), dan (3) *Cross-Dataset Transfer* (SIBI $\leftrightarrow$ ASL). Kriteria: setiap skenario menghasilkan *Accuracy*, *Macro-Precision*, *Macro-Recall*, *Macro-F1*, *Top-3 Accuracy*, *Confusion Matrix*, dan waktu inferensi per frame.
* **R6. Model Pembanding:** Minimal satu metode klasik pembanding (**HOG + KNN**) dan satu model *deep learning* transfer learning (**VGG-16** atau **AlexNet**). Kriteria: dilatih dan diuji menggunakan pembagian data (*split*) yang sama persis dengan HOG-SVM.
* **R7. Reproduksibilitas:** Pengaturan *random seed* global, pencatatan versi pustaka Python, serta skrip eksperimen yang terstruktur di dalam repositori.

### P1 — Sebaiknya Ada (Analisis Lanjutan & Demo Interaktif v1)
* **R8. Studi Ablasi HOG:** Pengujian sistematis variasi ukuran sel (`4x4`, `8x8`, `16x16`), jumlah bin orientasi (`6`, `9`, `12`), dan metode normalisasi blok (`L2`, `L2-Hys`).
* **R9. Augmentasi Data:** Penerapan rotasi kecil ($\pm 10^\circ$), translasi ringan, variasi kecerahan, dan opsi *horizontal flip* khusus pada data latih (*train split*) sesuai referensi Bheda & Radpour.
* **R10. Demo Webcam Real-Time (Teks & Suara / TTS):**
  * **R10a. Stabilisasi Prediksi (*Temporal Smoothing*):** Menggunakan *buffer* riwayat prediksi lintas *frame* dan mekanisme *dwell time* (menahan gestur selama 1–1,5 detik dengan *confidence* $\ge 70\%$) untuk mencegah kedipan prediksi maupun salah bunyi saat tangan berpindah posisi.
  * **R10b. Dua Mode Output (Per Huruf & Rangkai Kata):** Menyediakan mode *Instant Letter* (langsung menampilkan dan mengucapkan satu huruf begitu stabil) serta mode *Fingerspelling* (merangkai urutan huruf menjadi kata/kalimat di layar dilengkapi tombol kontrol spasi, hapus huruf terakhir, dan bersihkan teks).
  * **R10c. Sintesis Suara Asinkron (*Non-Blocking TTS*):** Mengintegrasikan pustaka *Text-to-Speech* lokal (`pyttsx3`) pada *thread* terpisah agar pelafalan suara huruf maupun kata tidak menghambat laju *frame* video webcam.
* **R11. Analisis Kelompok Huruf Mirip:** Identifikasi pasangan huruf yang paling sering tertukar (seperti kelompok `{A, E, M, N, S, T}` dan `{R, U}`) serta evaluasi peningkatan performa menggunakan *top-3 predictions*.

### P2 — Masa Depan (Pengembangan Pasca-v1)
* Integrasi koreksi kamus otomatis (seperti Aspell pada Pugeault & Bowden) untuk memperbaiki salah eja pada mode *fingerspelling*.
* Eksplorasi fusi fitur **HOG + LBP** (*Local Binary Patterns*) untuk meningkatkan ketahanan terhadap tekstur kulit dan pencahayaan.
* Dukungan huruf dinamis **J** dan **Z** menggunakan pelacakan titik sendi tangan (*MediaPipe*) dan pemodelan sekuensial.
* Pengemasan aplikasi ke antarmuka web/mobile ringan.

---

## 7. Metrik Keberhasilan
* **Leading Metrics (Selama Eksperimen):** Akurasi validasi silang, waktu ekstraksi fitur dan inferensi per *frame* (ms), serta jumlah pasangan huruf dengan tingkat kesalahan > 10%.
* **Lagging Metrics (Akhir Proyek):**
  * Akurasi rata-rata skenario *Leave-One-Signer-Out* (LOSO).
  * Selisih (*gap*) akurasi antara *random split* dan evaluasi lintas penutur (semakin kecil menunjukkan generalisasi semakin baik).
  * Hasil akurasi uji transfer lintas dataset (SIBI $\leftrightarrow$ ASL).
  * Uji signifikansi statistik (*McNemar's test* / *Wilcoxon signed-rank test*) terhadap model pembanding.
  * Kelancaran demonstrasi *real-time* (teks dan audio keluar akurat tanpa *lag* video).
* *Catatan Pelaporan:* Seluruh metrik kuantitatif dilaporkan dalam format **rata-rata $\pm$ simpangan baku** dari minimal 3 *random seed* berbeda.

---

## 8. Kebutuhan Skill

| Bidang | Skill yang Dibutuhkan | Tingkat |
| :--- | :--- | :--- |
| **Computer Vision** | Gradien citra, histogram orientasi (HOG), segmentasi warna kulit (HSV), manajemen ROI webcam | Menengah |
| **Machine Learning** | SVM (kernel RBF, parameter $C$ dan $\gamma$), multikelas OvO, validasi silang, *Grid Search* | Menengah |
| **Metodologi Evaluasi** | *Leave-one-signer-out*, pencegahan *data leakage*, *confusion matrix*, uji signifikansi statistik | Menengah |
| **Pemrograman** | Python, NumPy, Pandas, OpenCV, `scikit-image`, `scikit-learn`, Matplotlib, `threading`, `pyttsx3` | Menengah |
| **Deep Learning (Pembanding)** | Dasar PyTorch/Keras, *fine-tuning* VGG-16 atau AlexNet | Dasar–Menengah |
| **Penulisan Ilmiah** | Tinjauan pustaka, manajemen sitasi, pelaporan hasil yang objektif dan reproduksibel | Menengah |
| **Domain Bahasa Isyarat** | Pemahaman perbedaan alfabet SIBI, ASL, dan BISINDO; etika pengambilan data partisipan | Dasar |

---

## 9. Kebutuhan Tools dan Sumber Daya
* **Perangkat Keras:** Laptop CPU standar (cukup untuk pelatihan dan inferensi HOG-SVM serta demo webcam); GPU lokal atau Google Colab (hanya digunakan untuk pelatihan model pembanding CNN); webcam internal/eksternal.
* **Perangkat Lunak:** Python 3.10+, OpenCV (`opencv-python`), `scikit-image`, `scikit-learn`, `pyttsx3` (TTS lokal), PyTorch/TensorFlow (untuk pembanding CNN), Matplotlib/Seaborn, Git.
* **Dataset:** SIBI (Kaggle, Afkaar), ASL Massey/NZ (Barczak et al.), dan Surrey (Pugeault & Bowden). Wajib memverifikasi lisensi, resolusi, jumlah sampel, serta ketersediaan identitas penutur (`signer_id`) sebelum eksperimen.
* **Literatur Inti:** Dalal & Triggs (2005); Hsu & Lin (2002); Freeman & Roth (1994); Dardas & Georganas (2011); Dong et al. (2015); Pugeault & Bowden (2011); Bheda & Radpour (2017); Al Rivan & Hartoyo (2022); Rasuandi et al. (2023).
* **Etika Penelitian:** Jika melakukan perekaman dataset tambahan secara mandiri untuk memenuhi skenario LOSO, wajib menyertakan lembar persetujuan (*informed consent*) partisipan tanpa menyimpan data identitas sensitif.

---

## 10. Rencana Fase dan Timeline (14 Minggu)

| Fase | Minggu | Keluaran Utama (*Deliverables*) |
| :--- | :--- | :--- |
| **1. Kajian Pustaka & Penyiapan Data** | 1–3 | Tabel perbandingan *state-of-the-art*, kurasi dan standardisasi dataset 24 kelas (serta perekaman data penutur tambahan jika diperlukan). |
| **2. Pembangunan Baseline HOG-SVM** | 4–6 | Implementasi modul R1–R4, *unit test* anti-*data leakage*, dan hasil awal skenario *random split*. |
| **3. Evaluasi Ketat & Ablasi** | 7–9 | Hasil skenario *Leave-One-Signer-Out*, uji transfer lintas dataset (SIBI $\leftrightarrow$ ASL), augmentasi data, dan studi ablasi parameter HOG. |
| **4. Model Pembanding & Analisis** | 10–12 | Pelatihan pembanding HOG+KNN dan CNN (VGG-16/AlexNet) pada *split* yang sama, uji signifikansi statistik, serta analisis huruf mirip dan *top-k*. |
| **5. Demo Interaktif & Penulisan** | 13–14 | Integrasi demo webcam *real-time* dengan *dwell time* dan *Text-to-Speech* (`pyttsx3`), penyusunan laporan skripsi/naskah publikasi. |

---

## 11. Risiko dan Mitigasi

| Risiko | Dampak | Strategi Mitigasi |
| :--- | :--- | :--- |
| **Dataset SIBI publik tidak memiliki label penutur** | Skenario evaluasi LOSO (G2) terhambat | Siapkan skrip perekam mandiri untuk mengumpulkan data dari 5–10 relawan dengan struktur folder per `signer_id`. |
| **Akurasi turun tajam lintas penutur/dataset** | Target G2/G5 tidak tercapai | Terapkan augmentasi ringan, segmentasi latar HSV, dan laporkan selisih akurasi secara jujur sebagai temuan ilmiah. |
| **Huruf mirip saling tertukar** | Akurasi kelas tertentu rendah | Lakukan analisis pasangan tertukar pada *confusion matrix* dan tampilkan *top-3 predictions* pada antarmuka demo. |
| **Kebocoran data (*Data Leakage*)** | Klaim akurasi terlalu optimistis dan tidak valid | Terapkan *GroupKFold* berbasis `signer_id`, lakukan *fit scaler* dan augmentasi hanya pada *train split*, serta buat *unit test* otomatis. |
| **Suara TTS membuat video webcam patah-patah** | Pengalaman demo terganggu dan *frame rate* turun | Jalankan fungsi `pyttsx3` di dalam *worker thread* terpisah dan batasi pemicuan suara menggunakan *dwell time*. |
| **Klaim akurasi berlebihan dari literatur** | Kesalahan ekspektasi dan perbandingan tidak adil | Hindari menjadikan klaim 99% pada data penutur tunggal sebagai patokan utama tanpa catatan metodologis. |

---

## 12. Pertanyaan Terbuka
1. **[Data — Blokir]:** Apakah dataset SIBI publik yang dipilih (misal Kaggle/Afkaar) memiliki pemisahan identitas penutur? Jika tidak, berapa jumlah minimal relawan yang akan direkam secara mandiri untuk validasi LOSO?
2. **[Pembimbing — Blokir]:** Apakah fokus utama skripsi mencakup eksperimen penuh pada kedua bahasa (SIBI dan ASL beserta uji transfernya), atau menjadikan SIBI sebagai fokus utama dan ASL sebagai pembanding lintas dataset?
3. **[Data]:** Bagaimana ketentuan lisensi publikasi masing-masing dataset (Massey/NZ, Surrey, SIBI Kaggle) apabila grafik sampel citra ditampilkan di dalam naskah publikasi?
4. **[Pembimbing]:** Untuk model pembanding CNN (R6), apakah wajib melatih ulang VGG-16/AlexNet pada *split* data penelitian sendiri, atau diperbolehkan membandingkan langsung dengan angka laporan Al Rivan & Hartoyo (2022)?
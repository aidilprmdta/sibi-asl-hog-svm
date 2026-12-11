# User Flow: SIBI/ASL HOG-SVM (v0.3)

Dokumen ini menjelaskan alur tiga pengguna utama, spesifikasi layar demo interaktif (teks & suara), penanganan keadaan khusus, serta diagram alur sistem. Rujukan: PRD v0.3 (bagian 5, 6, dan 10), API Contract, Scenario Fixtures (U-01 sampai U-07).

---

## 1. Aktor dan Tujuan

| Aktor | Tujuan | Antarmuka |
| :--- | :--- | :--- |
| **Peneliti / Mahasiswa** | Menjalankan eksperimen reproduksibel (*Random*, *LOSO*, *Cross-Dataset*), melakukan ablasi parameter HOG, dan membandingkan model pembanding. | CLI (`Makefile` / Python scripts) dan Jupyter Notebook |
| **Penyandang Tunawicara, Pembelajar, & Guru** | Melakukan isyarat huruf di depan webcam untuk mendapatkan umpan balik visual (teks/skor) dan audio (*Text-to-Speech*) per huruf maupun rangkai kata (*fingerspelling*). | Demo Web Interaktif (Streamlit) atau Desktop (OpenCV) |
| **Pengembang Aksesibilitas** | Mengintegrasikan layanan prediksi huruf dan sintesis suara lokal ke aplikasi pihak ketiga dengan latensi rendah. | Local REST API (FastAPI) |

---

## 2. Flow A: Peneliti (Eksperimen End-to-End)

1. Menyiapkan lingkungan kerja (`make setup`) dan menempatkan dataset mentah di `data/raw/`.
2. Menyiapkan berkas manifest (`metadata.csv`) dengan kolom wajib `path,label,signer_id,dataset`.
3. Menjalankan `make ingest` (`dataset_loader.py`). Sistem memvalidasi manifest:
   * Jika ditemukan label terlarang (`J` atau `Z`), *path* ganda, atau berkas citra rusak/hilang, proses berhenti dan menampilkan nomor baris bermasalah untuk diperbaiki peneliti.
4. Mengatur parameter eksperimen pada `configs/config.yaml` (ukuran citra, opsi segmentasi HSV, parameter HOG, grid hyperparameter SVM, dan *random seed*).
5. Menjalankan `make train` (`svm_trainer.py`). Sistem melakukan *Grid Search* berbasis *GroupKFold* (jika `signer_id` tersedia) atau *StratifiedKFold* tanpa menyentuh data uji, lalu menyimpan `StandardScaler` + model terbaik (`.joblib`).
6. Menjalankan `make eval` (`evaluator.py`) untuk skenario `random`, `loso`, dan `cross` (*SIBI $\leftrightarrow$ ASL*), serta menjalankan model pembanding (`HOG+KNN` dan `VGG-16/AlexNet`) pada *split* yang sama.
7. Menjalankan `make report` (`statistical_report.py` & `error_analysis.py`) untuk menghasilkan tabel metrik (`mean ± std`), uji signifikansi statistik, dan *confusion matrix*.
8. Menganalisis pasangan huruf mirip (`A/E/M/N/S/T`, `R/U`); memperbarui `config.yaml` untuk studi ablasi HOG dan mengulang dari **langkah 5** bila diperlukan.
9. Menyimpan hasil akhir eksperimen ke `outputs/reports/results.csv` untuk naskah skripsi/publikasi.

---

## 3. Flow B: Penyandang Tunawicara / Pembelajar (Demo Interaktif Teks & Suara)

1. **Membuka Aplikasi Demo:** Layar menampilkan petunjuk ringkas (posisikan satu tangan di dalam kotak ROI, jarak cukup dekat, pencahayaan merata, latar polos bila memungkinkan, serta catatan bahwa huruf dinamis `J` dan `Z` belum didukung).
2. **Inisialisasi Kamera & Audio:** Sistem memeriksa ketersediaan modul TTS lokal (`pyttsx3`) dan meminta izin akses webcam:
   * **Izin kamera diberikan:** Pratinjau video *real-time* tampil dengan kotak pandu *Region of Interest* (ROI).
   * **Izin kamera ditolak / tidak tersedia:** Tampil pesan penjelasan ramah dan tombol **Unggah Gambar** sebagai mode cadangan (*fallback* klasifikasi statis).
3. **Pemilihan Mode Interaksi:** Pengguna memilih salah satu dari dua mode operasi:
   * **Mode 1 — Huruf Langsung (*Instant Letter-to-Speech*):** Setiap huruf yang stabil langsung ditampilkan besar dan dilafalkan suaranya.
   * **Mode 2 — Rangkai Kata (*Fingerspelling-to-Speech*):** Huruf-huruf yang stabil dirangkai menjadi kata/kalimat di kotak teks sebelum dibacakan utuh.
4. **Deteksi *Real-Time* & *Dwell Time*:**
   * Pengguna membentuk gestur huruf di dalam kotak ROI.
   * Setiap *frame* diproses secara lokal atau dikirim ke API (`POST /v1/predict`), lalu distabilkan melalui *ring-buffer* mayoritas.
   * Jika huruf yang sama bertahan stabil dengan skor keyakinan $\ge 70\%$ selama durasi tunggu (*dwell time* $\approx 1,2$ detik), *progress bar* di tepi ROI terisi penuh dan huruf terkunci.
   * Jika skor di bawah ambang atau tangan bergerak (*noise*), *timer* otomatis ter-reset dan tampil indikator lembut (*"Tahan posisi tangan lebih stabil"*).
5. **Keluaran Teks & Suara:**
   * **Pada Mode 1:** Huruf terpilih tampil besar beserta daftar *Top-3* kandidat, dan sistem memicu suara huruf tersebut secara asinkron (misal: *"A"*).
   * **Pada Mode 2:** Huruf ditambahkan ke *buffer* teks (`current_word`). Pengguna dapat menekan `SPACE` (menambah spasi sekaligus melafalkan kata terakhir), `BACKSPACE` (menghapus 1 huruf terakhir), `C` (menghapus seluruh kalimat), atau `ENTER` (membacakan seluruh kalimat lewat TTS).
6. **Penanganan Gangguan Layanan:** Jika layanan prediksi terputus atau modul suara gagal dimuat, layar tetap menampilkan status peringatan jelas beserta tombol **Coba Lagi** tanpa membuat antarmuka *freeze* atau kosong.

---

## 4. Flow C: Pengembang (Integrasi REST API)

1. Menjalankan layanan API lokal (`make serve`) dan membuka dokumentasi interaktif OpenAPI di `/docs`.
2. Memanggil `GET /v1/health` untuk memverifikasi status model (`ready`), ketersediaan modul TTS, dan waktu muat.
3. Memanggil `GET /v1/labels` dan `GET /v1/models` untuk mengambil daftar 24 kelas valid (`A–I, K–Y`) serta parameter HOG aktif.
4. Memanggil `POST /v1/predict` dengan mengirimkan potongan gambar ROI tangan (dan parameter opsional `speak=true` bila ingin server lokal langsung menyuarakan hasil).
5. Memanggil `POST /v1/tts/speak` apabila aplikasi klien ingin melafalkan rangkaian kata/kalimat hasil *fingerspelling* kapan saja.
6. Menangani respons secara terstruktur: membaca `prediction.label`, `prediction.confidence`, dan `prediction.top_k` saat sukses; memetakan kegagalan berdasarkan `error.code` (lihat API Contract).

---

## 5. Spesifikasi Layar Demo

| Layar / Panel | Elemen Antarmuka | Perilaku Sistem |
| :--- | :--- | :--- |
| **L1 — Layar Utama (Live Webcam)** | Petunjuk 3 baris, pemilihan Mode (*Per Huruf* / *Rangkai Kata*), pratinjau kamera dengan kotak ROI + *progress bar dwell time*, tombol *Mute/Unmute Audio*, serta tautan *Unggah Gambar*. | Tombol kontrol aktif begitu kamera siap; *progress bar* mengisi secara *real-time* saat gestur stabil. |
| **L2 — Panel Hasil & Rangkai Teks** | Kartu huruf prediksi berukuran besar, daftar *Top-3* kandidat dengan batang persentase skor, kotak teks kalimat (*Fingerspelling Buffer*), tombol aksi (`Spasi & Ucapkan`, `Hapus Huruf`, `Bersihkan`, `Baca Kalimat`). | Skor ditampilkan sebagai tingkat keyakinan (*estimasi*); pelafalan audio berjalan di *thread* latar belakang agar video tidak patah-patah. |
| **L3 — Layar Cadangan (*Fallback Upload*)** | Area unggah berkas gambar (`.jpg`/`.png`), pratinjau citra, hasil prediksi *Top-3*, tombol *Ucapkan Huruf*, dan tombol *Kembali ke Kamera*. | Muncul otomatis jika izin kamera ditolak atau perangkat tidak memiliki webcam. |
| **L4 — Status / Error** | Pesan ringkas dalam bahasa non-teknis dengan kontras tinggi dan tombol **Coba Lagi**. | Tidak pernah menampilkan *stack trace* atau pesan error teknis mentah ke pengguna akhir. |

*Pedoman Aksesibilitas (Tunarungu & Lawan Bicara):* Menggunakan kontras warna tinggi, ukuran huruf hasil prediksi yang besar dan mudah dibaca dari jarak $\ge 1$ meter, serta menyajikan seluruh status sistem secara **ganda (visual teks/ikon + audio TTS)** sehingga ramah baik bagi penyandang tunawicara maupun lawan bicara dengar.

---

## 6. Keadaan Khusus dan Penanganan

| Keadaan | Pemicu | Perilaku Sistem & Pesan Pengguna |
| :--- | :--- | :--- |
| **Izin kamera ditolak / webcam sibuk** | Pengguna menolak izin browser atau kamera dipakai aplikasi lain. | Menampilkan pesan *"Kamera tidak dapat diakses"* dan langsung mengarahkan ke mode **Unggah Gambar**. |
| **Berkas bukan gambar / rusak** | Pengguna mengunggah format tidak didukung (`INVALID_IMAGE` / `UNSUPPORTED_MEDIA_TYPE`). | Menampilkan pesan *"Format berkas tidak didukung. Gunakan gambar JPG atau PNG."* |
| **Ukuran gambar terlalu besar** | Unggahan melebihi batas 5 MB (`IMAGE_TOO_LARGE`). | Menampilkan pesan *"Ukuran gambar maksimal 5 MB."* |
| **Skor keyakinan rendah** | Skor tertinggi $< 70\%$ (`LOW_CONFIDENCE`). | *Dwell timer* ditahan; muncul label lembut *"Belum yakin — dekatkan tangan ke kotak & gunakan latar polos"* beserta 3 kandidat teratas. |
| **Tangan terlalu kecil di ROI** | Kontur/gradien tangan hanya mengisi sebagian kecil kotak ROI. | Menampilkan saran visual *"Posisikan tangan memenuhi kotak pandu"* (HOG optimal bila objek tangan dominan). |
| **Modul suara (TTS) gagal / muted** | Perangkat tidak memiliki *audio output* atau pengguna menekan *Mute*. | Mode visual teks tetap berjalan normal; tampil ikon status *"Audio nonaktif — hasil tetap tampil sebagai teks"*. |
| **Layanan API mati** | Koneksi ke FastAPI gagal (*Connection Refused*). | Menampilkan banner *"Layanan prediksi tidak terhubung"* dengan tombol **Coba Lagi** tanpa menghapus teks yang sudah dirangkai. |
| **Model belum termuat** | Server masih melakukan inisialisasi (`MODEL_NOT_LOADED`). | Menampilkan status *"Sistem sedang menyiapkan model, mohon tunggu sebentar..."* |
| **Huruf dinamis J atau Z** | Pengguna mencoba menggerakkan jari membentuk J atau Z. | Petunjuk tetap di layar menginformasikan: *"Saat ini mendukung 24 huruf statis (huruf bergerak J dan Z belum tersedia)."* |

---

## 7. Kriteria Alur Berhasil

* **Pembelajar / Penyandang Tunawicara:** Dapat melihat prediksi huruf dan mendengar keluaran suaranya dalam $\le 3$ langkah sejak membuka demo (Buka demo $\rightarrow$ Izinkan kamera $\rightarrow$ Tahan isyarat tangan 1,2 detik).
* **Mode Rangkai Kata:** Dapat mengeja kata 4 huruf dan membacakannya lewat TTS dalam waktu $< 10$ detik tanpa *lag* video ($\ge 20$ FPS).
* **Peneliti:** Dapat mereproduksi seluruh eksperimen dari nol hingga menghasilkan `results.csv` hanya dengan urutan perintah `make` di `README.md`.
* **Pengembang:** Dapat menguji endpoint `/v1/predict` dan `/v1/tts/speak` dalam $< 10$ menit menggunakan contoh `curl` di API Contract.

---

## 8. Diagram Alur

### 8.1 Flow B: Pembelajar & Pengguna Tunawicara (Demo Webcam Teks & Suara)

```mermaid
flowchart TD
    Start([Buka Aplikasi Demo]) --> CheckCam{Izin & Akses<br/>Kamera Tersedia?}
    
    CheckCam -- Tidak --> Fallback[Layar L3: Mode Unggah Gambar]
    Fallback --> UploadImg[Pilih Berkas Gambar] --> CallAPI
    
    CheckCam -- Ya --> LiveCam[Layar L1: Pratinjau Webcam + Kotak ROI]
    LiveCam --> SelectMode[Pilih Mode: 1. Huruf Langsung / 2. Rangkai Kata]
    SelectMode --> CaptureROI[Potong Frame ROI Real-Time]
    CaptureROI --> CallAPI{Kirim ke Engine /<br/>POST /v1/predict}
    
    CallAPI -- Gagal / Timeout --> ErrScreen[Layar L4: Pesan Layanan Tidak Tersedia + Coba Lagi]
    ErrScreen --> LiveCam
    
    CallAPI -- Sukses --> CheckConf{Skor Tertinggi<br/>>= 70%?}
    CheckConf -- Tidak --> LowConf[Reset Dwell Timer & Tampilkan Top-3 + Saran Posisi]
    LowConf --> CaptureROI
    
    CheckConf -- Ya --> DwellCheck{Stabil Selama<br/>Dwell Time 1.2s?}
    DwellCheck -- Belum --> UpdateBar[Isi Progress Bar ROI] --> CaptureROI
    
    DwellCheck -- Tercapai --> ModeBranch{Cek Mode Aktif}
    ModeBranch -- Mode 1: Huruf --> ShowLetter[Tampilkan Huruf Besar + Ucapkan Huruf via TTS]
    ShowLetter --> CaptureROI
    
    ModeBranch -- Mode 2: Rangkai Kata --> AppendWord[Tambahkan Huruf ke Buffer Kata]
    AppendWord --> KeyAction{Aksi Pengguna?}
    KeyAction -- Lanjut Eja --> CaptureROI
    KeyAction -- SPACE / ENTER --> SpeakWord[Ucapkan Kata / Kalimat via TTS Async] --> CaptureROI
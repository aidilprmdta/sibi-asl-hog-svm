# Coding Instructions dan Tech Stack: SIBI/ASL HOG-SVM (v0.3)

Dokumen ini adalah panduan teknis bagi pengembang maupun *AI coding assistant* (seperti Cursor, Claude Code, atau Cline) dalam mengimplementasikan proyek. Dokumen terkait: **PRD v0.3**, **User Flow v0.3**, **Scenario Fixtures v0.3** (tes S/H/A/T/U), dan **API Contract**.

---

## 1. Cara Bekerja (Untuk Asisten Coding)

1. Baca PRD v0.3, API Contract, dan Scenario Fixtures v0.3 sebelum menulis kode.
2. Kerjakan tugas **T01–T16** (Bagian 6) secara berurutan. Setiap tugas dinyatakan selesai hanya apabila **Definition of Done**-nya terpenuhi dan seluruh pengujian terkait (`pytest`) lulus.
3. Terapkan pendekatan *test-first* atau tulis unit test bersamaan dengan modul yang dibuat.
4. Jika menemui ambiguitas yang memengaruhi validitas eksperimen (misal: dataset publik tidak memiliki kolom `signer_id`), **berhenti dan tanyakan**; jangan membuat identitas penutur palsu secara diam-diam.
5. Jangan mengubah struktur *endpoint* maupun format *error code* pada API Contract tanpa persetujuan.

---

## 2. Rekomendasi Tech Stack

Prinsip: ringan, berjalan di CPU standar (*CPU-only*), deterministik, dan selaras dengan literatur ilmiah (Dalal & Triggs; Hsu & Lin).

| Lapisan | Pilihan Utama | Alasan Teknis | Alternatif |
| :--- | :--- | :--- | :--- |
| **Bahasa** | Python 3.11+ | Dukungan *type hinting* modern & performa optimal untuk pustaka CV/ML | - |
| **Manajemen Paket** | `uv` atau `pip` + `requirements.lock` | Versi dependensi terkunci demi reproduksibilitas penuh | Poetry |
| **Baca/Praproses Citra** | `opencv-python-headless` (API/Train) / `opencv-python` (Demo lokal) | Dekode gambar, *padding* persegi, *grayscale*, *resize*, segmentasi HSV | Pillow |
| **Ekstraksi Fitur HOG** | `scikit-image` (`skimage.feature.hog`) | Gradien tengah `[-1, 0, 1]`, 9 bin orientasi ($0\text{--}180^\circ$), normalisasi `L2-Hys` | `cv2.HOGDescriptor` |
| **Klasifier Utama** | `scikit-learn` `SVC(kernel="rbf")` | Membungkus LIBSVM dengan skema multikelas *one-vs-one* (OvO) | `LinearSVC` |
| **Data Tabular** | `pandas` | Manajemen manifest dataset & pencatatan hasil eksperimen | - |
| **Penyimpanan Model** | `joblib` + `config.json` | Serialisasi aman untuk `Pipeline` (`StandardScaler
# Scenario Fixtures: Data dan Skenario Uji

Dokumen ini mendefinisikan data uji, skenario, dan hasil yang diharapkan agar pipeline HOG-SVM dan API dapat diuji otomatis tanpa dataset asli. Angka ambang (threshold) adalah titik awal dan harus diverifikasi setelah fixture pertama kali dibuat.

## 1. Prinsip

- Tes unit **tidak boleh** bergantung pada dataset SIBI/ASL asli (besar, berlisensi). Pakai data sintetis kecil yang dibuat deterministik (seed 42).
- Fixture yang besar atau mudah dibuat ulang (mis. berkas 6 MB) dibuat saat tes berjalan, bukan di-commit.
- Hasil emas (*golden*) dibekukan sekali dari run yang sudah ditinjau manusia, lalu hanya diubah dengan alasan tertulis.

## 2. Struktur Folder

```text
tests/
  conftest.py
  fixtures/
    generate_synthetic.py        # membuat dataset sintetis
    manifests/
      manifest_valid.csv
      manifest_bad_label.csv     # berisi label J dan Z
      manifest_duplicate.csv     # path ganda
      manifest_missing_file.csv  # path tidak ada
    images/
      ok_L.png  ok_L.jpg  rgba.png  gray.png
      nonsquare_100x200.png  tiny_8x8.png  blank_white.png
      corrupt.png  not_image.txt  anim.gif
    golden/
      hog_const_64.npy
      hog_edge_64.npy
      metrics_3class.json
```

## 3. Dataset Sintetis

**Tujuan:** dataset kecil yang pasti dapat dipisahkan, berisi 3 penutur dengan bias berbeda, untuk menguji pipeline end-to-end dan logika pemisahan data.

- 24 kelas (label sama dengan `/v1/labels`) × 3 penutur × 8 gambar = **576 gambar**, ukuran 64×64, grayscale.
- Kelas `k` (0–23) = kombinasi **sudut garis** `[0°, 45°, 90°, 135°][k % 4]` dan **posisi** pada kisi 3×2 (`k // 4`, enam posisi). Garis tebal 3 piksel, panjang 20 piksel, dipusatkan di posisi tersebut.
- Derau Gaussian σ = 5 per gambar; jitter posisi ±2 piksel.
- Bias penutur: `signer_0` offset kecerahan 0, `signer_1` +20, `signer_2` −20.
- Semua acak memakai `numpy.random.default_rng(42)`.

**Contoh `manifest_valid.csv`**

```csv
path,label,signer_id,dataset
synthetic/signer_0/A_000.png,A,signer_0,synthetic
synthetic/signer_0/A_001.png,A,signer_0,synthetic
synthetic/signer_1/B_000.png,B,signer_1,synthetic
synthetic/signer_2/Y_007.png,Y,signer_2,synthetic
```

## 4. Skenario Data dan Evaluasi (S-xx)

| ID | Skenario | Given / When / Then | Hasil yang diharapkan |
| --- | --- | --- | --- |
| S-01 | Manifest valid | Given `manifest_valid.csv`; When divalidasi; Then lolos | 576 baris, 24 kelas, 24 × 24 = 576 gambar (24 per kelas) |
| S-02 | Label terlarang | Given manifest berisi J atau Z; When divalidasi; Then gagal | Pesan error menyebut nomor baris dan label |
| S-03 | Path ganda | Given path duplikat; When divalidasi; Then gagal | Error menyebut path yang duplikat |
| S-04 | File hilang | Given path tidak ada; When divalidasi; Then gagal | Error menyebut path yang hilang |
| S-05 | Random split | Given dataset sintetis; When latih dan uji (stratified 80/20, seed 42); Then akurasi tinggi | Akurasi ≥ 0,95 |
| S-06 | Leave-one-signer-out | Given 3 penutur; When evaluasi LOSO; Then 3 fold, 1 penutur uji per fold | Tidak ada `signer_id` yang sama di train dan test; akurasi rata-rata ≥ 0,90 |
| S-07 | Lintas dataset | Given dataset A (latih) dan B (uji); When evaluasi; Then tidak ada path yang sama | Evaluasi berjalan; hasil dilaporkan terpisah dari random split |
| S-08 | Kebocoran data | Given split acak dengan penutur sama di train dan test; When diperiksa oleh pemeriksa kebocoran; Then ditandai | Pemeriksa melaporkan penutur yang beririsan (untuk skenario LOSO harus kosong) |
| S-09 | Metrik benar | Given fixture `metrics_3class.json`; When metrik dihitung; Then cocok dengan nilai tangan | Lihat bagian 6 |
| S-10 | Reproduksibilitas | Given seed dan konfigurasi sama; When pipeline dijalankan dua kali; Then hasil sama | Akurasi dan prediksi identik |
| S-11 | Top-k | Given hasil prediksi probabilitas; When dihitung top-1, top-3; Then monoton | top-3 ≥ top-1 untuk semua fold |

## 5. Skenario Praproses dan HOG (H-xx)

| ID | Input | Hasil yang diharapkan |
| --- | --- | --- |
| H-01 | `ok_L.png` (RGB) | Keluaran uint8 bentuk (64, 64), dua kali jalan identik |
| H-02 | `rgba.png` | Alpha dibuang atau digabung ke latar; bentuk (64, 64), tanpa error |
| H-03 | `gray.png` | Tidak dikonversi dua kali; bentuk (64, 64) |
| H-04 | `nonsquare_100x200.png` | Dipadding ke persegi lalu diubah ukuran (aspek tangan tidak terdistorsi); bentuk (64, 64) |
| H-05 | `tiny_8x8.png` | Diperbesar ke 64×64 tanpa error |
| H-06 | Gambar konstan 64×64 | Vektor HOG panjang 1764, semua elemen 0 |
| H-07 | Gambar 64×64 sembarang, konfigurasi default | Panjang vektor tepat **1764** |
| H-08 | Gambar 128×128, konfigurasi default | Panjang vektor tepat **8100** |
| H-09 | Gambar tepi vertikal (kiri gelap, kanan terang) | Energi terkonsentrasi pada satu bin orientasi; vektor dibekukan di `hog_edge_64.npy` |
| H-10 | Ubah `orientations` ke 12 | Panjang berubah sesuai rumus (blok × 4 × 12) |

*Rumus panjang vektor:* sel per sisi = ukuran / 8; blok per sisi = sel − 1; panjang = blok² × (2×2) × jumlah bin. Untuk 64×64: 7² × 4 × 9 = 1764. Untuk 128×128: 15² × 4 × 9 = 8100.

Catatan: nilai persis vektor HOG bergantung versi pustaka. Bekukan golden dengan versi yang dikunci di lockfile dan bandingkan memakai toleransi (`atol=1e-6`).

## 6. Fixture Metrik

Tiga kelas, sembilan sampel, dihitung tangan untuk memverifikasi fungsi metrik.

```json
{
  "y_true": [0, 0, 0, 1, 1, 2, 2, 2, 2],
  "y_pred": [0, 0, 1, 1, 1, 2, 2, 0, 2],
  "expected": {
    "accuracy": 0.777778,
    "precision": [0.666667, 0.666667, 1.0],
    "recall": [0.666667, 1.0, 0.75],
    "f1": [0.666667, 0.8, 0.857143],
    "macro_f1": 0.774603,
    "confusion_matrix": [[2, 1, 0], [0, 2, 0], [1, 0, 3]]
  },
  "atol": 1e-5
}
```

## 7. Skenario API (A-xx)

Skenario ini memetakan ke kode error di dokumen API Contract. Seluruhnya dijalankan dengan `TestClient` FastAPI memakai model kecil yang dilatih dari dataset sintetis.

| ID | Permintaan | Status | Pemeriksaan |
| --- | --- | --- | --- |
| A-01 | POST `/v1/predict`, `file=ok_L.png` | 200 | Skema `PredictResponse` valid; `prediction` = elemen pertama `top_k`; `top_k` terurut menurun |
| A-02 | POST dengan `ok_L.jpg`, `top_k=5` | 200 | Tepat 5 kandidat; total skor ≤ 1 |
| A-03 | POST dengan `corrupt.png` | 400 | `error.code = INVALID_IMAGE` |
| A-04 | POST dengan `top_k=0` | 400 | `INVALID_PARAMETER` |
| A-05 | POST dengan `top_k=6` | 400 | `INVALID_PARAMETER` |
| A-06 | POST dengan `crop=magic` | 400 | `INVALID_PARAMETER` |
| A-07 | POST dengan `model_id=tidak_ada` | 404 | `MODEL_NOT_FOUND` |
| A-08 | POST dengan berkas > 5 MB (dibuat saat tes) | 413 | `IMAGE_TOO_LARGE` |
| A-09 | POST dengan `not_image.txt` dan `anim.gif` | 415 | `UNSUPPORTED_MEDIA_TYPE` |
| A-10 | POST tanpa field `file` | 422 | `VALIDATION_ERROR` |
| A-11 | Aplikasi dijalankan tanpa model; GET `/health` dan POST `/v1/predict` | 503 | `MODEL_NOT_LOADED` |
| A-12 | POST dengan `blank_white.png` | 200 | Tidak crash; skor tertinggi rendah (dicatat; bukan jaminan) |
| A-13 | Setiap respons | - | Header `X-Request-ID` ada dan sama dengan `request_id` |
| A-14 | GET `/v1/labels` | 200 | 24 label, tidak ada J dan Z |

**Contoh respons yang diharapkan (A-01), bentuk saja**

```json
{
  "request_id": "<uuid>",
  "model_id": "<model default>",
  "prediction": { "label": "<satu dari 24>", "score": "0..1" },
  "top_k": [ { "label": "...", "score": "..." } ],
  "hand_detected": null,
  "inference_ms": "> 0"
}
```

## 8. Skenario Demo/UI (U-xx)

| ID | Skenario | Hasil yang diharapkan |
| --- | --- | --- |
| U-01 | Pengguna menolak izin kamera | Pesan jelas dan opsi unggah gambar sebagai alternatif |
| U-02 | Gambar diambil lalu prediksi sukses | Huruf dan top-3 tampil dengan skor |
| U-03 | API mati | Pesan "layanan tidak tersedia" dengan tombol coba lagi, tidak terjadi layar kosong |
| U-04 | Skor tertinggi di bawah ambang (mis. 0,5; ambang dapat dikonfigurasi) | Tampilkan pesan "tidak yakin" dan tampilkan beberapa kandidat |
| U-05 | Berkas bukan gambar diunggah | Pesan kesalahan dari API ditampilkan dengan bahasa sederhana |

## 9. Cara Menjalankan

```bash
# membuat data sintetis dan manifest
python tests/fixtures/generate_synthetic.py --out data/synthetic --seed 42

# seluruh tes
pytest -q

# hanya skenario API
pytest -q -k "api"
```

## 10. Kriteria Lulus

- Semua skenario S, H, A lulus; U diverifikasi manual atau dengan tes UI sederhana.
- Tidak ada tes yang mengakses jaringan atau dataset asli.
- Perubahan golden disertai penjelasan di pesan commit.

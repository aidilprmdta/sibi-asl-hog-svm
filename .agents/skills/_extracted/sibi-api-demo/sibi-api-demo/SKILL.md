---
name: sibi-api-demo
description: Membangun layanan prediksi FastAPI dan demo Streamlit untuk model HOG-SVM alfabet isyarat sesuai API contract (endpoint /health, /v1/labels, /v1/models, /v1/predict, format error, X-Request-ID) beserta tes kontrak. Gunakan skill ini setiap kali pengguna meminta API, endpoint prediksi, FastAPI, Streamlit, demo webcam, upload gambar, kode error, atau integrasi model ke aplikasi, meskipun tidak menyebut "contract".
---

# SIBI API dan Demo

## Kontrak (sumber kebenaran; jangan diubah tanpa persetujuan)
- `GET /health` → `{status, model_loaded, model_id}`; 503 `MODEL_NOT_LOADED` bila model belum termuat.
- `GET /v1/labels` → 24 label (tanpa J dan Z).
- `GET /v1/models` → daftar model, konfigurasi HOG/SVM, metrik (null bila belum dievaluasi).
- `POST /v1/predict` (multipart): `file` (wajib, JPEG/PNG, ≤ 5 MB), `model_id`, `top_k` (1–5, default 3), `crop` (`none`/`auto`).
  Respons: `request_id, model_id, prediction{label,score}, top_k[], hand_detected, inference_ms`.
- Error seragam: `{"error":{"code","message","request_id"}}`.

| HTTP | code |
|---|---|
| 400 | INVALID_IMAGE, INVALID_PARAMETER |
| 404 | MODEL_NOT_FOUND |
| 413 | IMAGE_TOO_LARGE |
| 415 | UNSUPPORTED_MEDIA_TYPE |
| 422 | VALIDATION_ERROR |
| 503 | MODEL_NOT_LOADED |

## Aturan implementasi
1. Muat model sekali saat startup (`lifespan`), bukan per permintaan.
2. Periksa **magic bytes** (JPEG `FF D8 FF`, PNG `89 50 4E 47`), bukan hanya `content-type`.
3. `cv2.imdecode` gagal → 400 `INVALID_IMAGE`. `top_k`/`crop` tidak valid → 400 `INVALID_PARAMETER` (validasi manual). `file` hilang → 422 lewat handler `RequestValidationError` ke format error kontrak.
4. Middleware: `request_id` UUID + header `X-Request-ID` di semua respons.
5. Gambar tidak disimpan dan tidak dicatat di log.
6. `inference_ms` hanya mengukur praproses + HOG + prediksi (`time.perf_counter`).
7. `score` adalah estimasi probabilitas; di UI jangan tampil sebagai kepastian.
8. Praproses/HOG memakai fungsi yang sama dengan training (impor dari pustaka inti).

## Demo Streamlit
- `st.camera_input` + alternatif unggah berkas. Tampilkan huruf besar, top-3 dengan skor, peringatan "tidak yakin" bila skor tertinggi < ambang (konfigurasi).
- Tangani: izin kamera ditolak, API mati (tombol Coba lagi), berkas bukan gambar. Tidak boleh ada layar kosong atau jejak teknis.
- Catatan di petunjuk: J dan Z belum didukung; tangan harus besar dan jelas di bingkai.

## Tes (wajib)
`TestClient` + model kecil dari data sintetis. Setiap kode error di tabel punya minimal satu tes; periksa urutan `top_k` menurun, jumlah elemen = `top_k`, header `X-Request-ID` = `request_id`, dan skema respons.

## Jangan
Menambah field/endpoint tanpa memperbarui kontrak dan tes; mengembalikan stack trace; menyimpan unggahan ke disk.

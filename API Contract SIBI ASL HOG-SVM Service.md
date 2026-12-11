# API Contract: SIBI/ASL HOG-SVM Service (v0.3)

**Versi API:** v1 · **Base URL (lokal):** `http://localhost:8000` · **Format:** JSON (kecuali unggah gambar: `multipart/form-data`) · **Autentikasi:** tidak ada pada v1 (hanya lokal). Jika di-deploy publik, tambahkan header `X-API-Key` (P2).

Kontrak ini adalah sumber kebenaran (*single source of truth*). Dokumentasi OpenAPI (`/docs`) yang dihasilkan otomatis oleh FastAPI wajib selaras dengan dokumen ini dan diverifikasi melalui suite pengujian `tests/test_api.py` (`A-01` s.d. `A-18`).

---

## 1. Ringkasan Endpoint

| Metode | Path | Fungsi |
| :--- | :--- | :--- |
| `GET` | `/health` | Status layanan, kesiapan model, dan status mesin audio TTS |
| `GET` | `/v1/labels` | Daftar 24 label statis yang didukung (`A–I, K–Y`) |
| `GET` | `/v1/models` | Daftar model terpasang beserta konfigurasi HOG/SVM dan metrik evaluasi |
| `POST` | `/v1/predict` | Prediksi huruf dari satu gambar (dengan opsi memicu suara TTS langsung) |
| `POST` | `/v1/tts/speak` | Melafalkan teks huruf atau kata hasil *fingerspelling* melalui audio lokal |

---

## 2. GET /health

Memeriksa kesiapan server, status pemuatan model default, serta ketersediaan modul *Text-to-Speech* (`pyttsx3`).

**200 OK**

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_id": "hogsvm-sibi-64-v1",
  "tts_available": true
}
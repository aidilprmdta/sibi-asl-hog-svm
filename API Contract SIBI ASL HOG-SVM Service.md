# API Contract: SIBI/ASL HOG-SVM Service

**Versi API:** v1 · **Base URL (lokal):** `http://localhost:8000` · **Format:** JSON (kecuali unggah gambar: `multipart/form-data`) · **Autentikasi:** tidak ada pada v1 (hanya lokal). Jika di-deploy publik, tambahkan header `X-API-Key` (P2).

Kontrak ini adalah sumber kebenaran. OpenAPI yang dibuat otomatis oleh FastAPI wajib sesuai dengan dokumen ini, dan ada tes kontrak yang memeriksanya.

## 1. Ringkasan Endpoint

| Metode | Path | Fungsi |
| --- | --- | --- |
| GET | `/health` | Status layanan dan model |
| GET | `/v1/labels` | Daftar 24 label yang didukung |
| GET | `/v1/models` | Daftar model terpasang beserta konfigurasi dan metrik |
| POST | `/v1/predict` | Prediksi huruf dari satu gambar |

## 2. GET /health

**200 OK**

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_id": "hogsvm-sibi-64-v1"
}
```

Jika model belum termuat: **503** dengan error `MODEL_NOT_LOADED` (lihat bagian 6).

## 3. GET /v1/labels

**200 OK**

```json
{
  "labels": ["A","B","C","D","E","F","G","H","I","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y"],
  "excluded": ["J","Z"],
  "note": "J dan Z dikecualikan karena berupa gerakan (dinamis)."
}
```

## 4. GET /v1/models

**200 OK**

```json
{
  "models": [
    {
      "model_id": "hogsvm-sibi-64-v1",
      "trained_on": ["sibi"],
      "input_size": [64, 64],
      "hog": {
        "orientations": 9,
        "pixels_per_cell": [8, 8],
        "cells_per_block": [2, 2],
        "block_norm": "L2-Hys"
      },
      "svm": { "kernel": "rbf", "C": 10.0, "gamma": 0.001 },
      "metrics": {
        "random_split_accuracy": null,
        "leave_one_signer_out_accuracy": null
      },
      "default": true
    }
  ]
}
```

Nilai `C`, `gamma`, dan metrik di atas hanya contoh bentuk. Isi sebenarnya berasal dari `metrics.json` hasil training; `null` bila belum dievaluasi.

## 5. POST /v1/predict

**Content-Type:** `multipart/form-data`

| Field | Tipe | Wajib | Default | Keterangan |
| --- | --- | --- | --- | --- |
| `file` | file (JPEG/PNG) | ya | - | Gambar tangan. Maks 5 MB. |
| `model_id` | string | tidak | model default | Harus ada di `/v1/models`. |
| `top_k` | integer 1–5 | tidak | 3 | Jumlah kandidat dikembalikan. |
| `crop` | string `none` atau `auto` | tidak | `none` | `auto` memotong area tangan sebelum HOG (jika modul pemotongan tersedia). |

**200 OK**

```json
{
  "request_id": "7f3b2c1e-5a9d-4c0e-9d52-2b1f6f0f0a11",
  "model_id": "hogsvm-sibi-64-v1",
  "prediction": { "label": "L", "score": 0.91 },
  "top_k": [
    { "label": "L", "score": 0.91 },
    { "label": "Y", "score": 0.05 },
    { "label": "G", "score": 0.02 }
  ],
  "hand_detected": null,
  "inference_ms": 14.2
}
```

**Aturan respons**

- `top_k` terurut menurun berdasarkan `score`; elemen pertama sama dengan `prediction`.
- `score` adalah estimasi probabilitas dari SVM (probability=True, Platt scaling). Ini estimasi, bukan jaminan kalibrasi; jangan menampilkannya sebagai persentase kebenaran mutlak.
- Jumlah elemen `top_k` sama dengan parameter `top_k`; total skor top-k ≤ 1.
- `hand_detected` bernilai `null` bila `crop=none`, serta `true` atau `false` bila `crop=auto`. Bila `false`, prediksi tetap dijalankan pada gambar penuh dan klien sebaiknya menampilkan peringatan.
- `inference_ms` hanya mengukur praproses, HOG, dan prediksi di server (bukan waktu jaringan).

**Contoh curl**

```bash
curl -X POST http://localhost:8000/v1/predict \
  -F "file=@sample_L.png" \
  -F "top_k=3"
```

## 6. Format Error

Semua error memakai bentuk yang sama:

```json
{
  "error": {
    "code": "INVALID_IMAGE",
    "message": "File tidak dapat dibaca sebagai gambar.",
    "request_id": "7f3b2c1e-5a9d-4c0e-9d52-2b1f6f0f0a11"
  }
}
```

| HTTP | `code` | Kondisi |
| --- | --- | --- |
| 400 | `INVALID_IMAGE` | File rusak atau bukan gambar yang dapat didekode |
| 400 | `INVALID_PARAMETER` | `top_k` di luar 1–5, `crop` bukan `none`/`auto` |
| 404 | `MODEL_NOT_FOUND` | `model_id` tidak terdaftar |
| 413 | `IMAGE_TOO_LARGE` | Ukuran file > 5 MB |
| 415 | `UNSUPPORTED_MEDIA_TYPE` | Bukan JPEG atau PNG |
| 422 | `VALIDATION_ERROR` | Field `file` tidak ada |
| 503 | `MODEL_NOT_LOADED` | Model gagal atau belum dimuat |

Kesalahan tak terduga mengembalikan 500 dengan `code` = `INTERNAL_ERROR` tanpa membocorkan detail internal.

## 7. Skema Data (acuan Pydantic)

```python
class Candidate(BaseModel):
    label: str          # salah satu dari 24 label
    score: float        # 0..1

class PredictResponse(BaseModel):
    request_id: str
    model_id: str
    prediction: Candidate
    top_k: list[Candidate]
    hand_detected: bool | None
    inference_ms: float

class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str

class ErrorResponse(BaseModel):
    error: ErrorBody
```

## 8. Aturan Tambahan

- Setiap respons menyertakan header `X-Request-ID` yang sama dengan `request_id`.
- Gambar unggahan tidak disimpan ke disk dan tidak dicatat di log.
- Perubahan yang merusak kompatibilitas harus menaikkan versi path (`/v2/...`); penambahan field baru bersifat kompatibel.
- CORS: izinkan origin demo lokal saja secara default.

## 9. Tes Kontrak

Skenario uji API (A-01 sampai A-12) didefinisikan di dokumen **Scenario Fixtures**. Setiap kode error di bagian 6 wajib punya minimal satu tes.

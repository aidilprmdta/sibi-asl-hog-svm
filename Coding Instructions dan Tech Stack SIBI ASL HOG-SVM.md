# Coding Instructions dan Tech Stack: SIBI/ASL HOG-SVM

Dokumen ini untuk pengembang atau asisten coding (mis. Claude Code) yang mengimplementasikan proyek. Dokumen terkait: **PRD** (kebutuhan FR-xx), **API Contract**, **Scenario Fixtures** (tes S/H/A/U), **User Flow**.

## 1. Cara Bekerja (untuk asisten coding)

1. Baca PRD, API Contract, dan Scenario Fixtures sebelum menulis kode.
2. Kerjakan tugas T01–T14 (bagian 6) berurutan. Setiap tugas selesai hanya bila **Definition of Done**-nya terpenuhi dan `pytest` lulus.
3. Tulis tes terlebih dahulu (atau bersamaan) untuk skenario terkait.
4. Jika menemui ambiguitas yang mengubah hasil (mis. dataset tidak memiliki `signer_id`), berhenti dan tanyakan; jangan menebak.
5. Jangan mengubah API Contract tanpa persetujuan; bila perlu perubahan, usulkan dulu.

## 2. Rekomendasi Tech Stack

Prinsip: ringan, CPU-only, mudah direproduksi, sesuai literatur (HOG + SVM RBF, pustaka setara LIBSVM).

| Lapisan | Pilihan | Alasan | Alternatif |
| --- | --- | --- | --- |
| Bahasa | Python 3.11+ | Ekosistem CV/ML paling lengkap | - |
| Manajemen paket | `uv` atau `pip` + lockfile | Versi terkunci demi reproduksibilitas | Poetry |
| Baca/praproses gambar | OpenCV (`opencv-python-headless`) | Dekode, grayscale, resize, HSV | Pillow |
| Fitur HOG | `scikit-image` (`skimage.feature.hog`) | Gradien tengah, 9 bin tak bertanda, L2-Hys, selaras Dalal & Triggs | `cv2.HOGDescriptor` |
| Klasifier | `scikit-learn` `SVC(kernel="rbf")` | Membungkus LIBSVM; multikelas one-vs-one (seperti Hsu & Lin) | LinearSVC (lebih cepat, biasanya kurang akurat) |
| Data tabular | `pandas` | Manifest, hasil eksperimen | - |
| Penyimpanan model | `joblib` + `config.json` | Standar scikit-learn | ONNX (P2) |
| Konfigurasi | YAML + `pydantic-settings` | Parameter terpisah dari kode | Hydra |
| CLI | `Typer` | Perintah `ingest`, `train`, `eval`, `report` | argparse |
| API | `FastAPI` + `Uvicorn` + `python-multipart` + Pydantic v2 | OpenAPI otomatis, validasi skema | Flask |
| Demo | `Streamlit` (`st.camera_input`) | Tercepat untuk v1 | HTML+JS klien real-time (P1) |
| Visualisasi | `matplotlib`, `seaborn` | Confusion matrix, grafik | - |
| Pembanding CNN | `PyTorch` + `torchvision` (VGG-16) atau Keras | Fine-tuning mudah; GPU via Google Colab | TensorFlow/Keras |
| Pemotongan tangan (opsional) | Ambang kulit HSV (baseline, Dardas) atau MediaPipe Hands | HOG butuh tangan dominan di gambar (Freeman & Roth). MediaPipe adalah saran tambahan, tidak berasal dari paper yang diunggah | YOLO (lebih berat) |
| Tes | `pytest`, `pytest-cov`, `httpx` | `TestClient` FastAPI | - |
| Kualitas kode | `ruff` (lint + format), `mypy` (opsional), `pre-commit` | Konsistensi | black + flake8 |
| Pelacakan eksperimen | CSV/JSON sederhana; MLflow opsional | Cukup untuk skripsi | Weights & Biases |
| Pengemasan | Docker (opsional) | Jalankan API tanpa setup manual | - |

Kunci versi pustaka di lockfile; jangan menulis nomor versi dari ingatan. Gunakan versi stabil saat dikerjakan.

## 3. Struktur Repositori

```text
sibi-hogsvm/
  pyproject.toml
  Makefile
  README.md
  configs/
    default.yaml
    ablation_hog.yaml
  data/                      # di-gitignore
    raw/  processed/
  artifacts/                 # di-gitignore
    models/<model_id>/       # model.joblib, config.json, metrics.json
    reports/
  src/sibi_hogsvm/
    __init__.py
    config.py
    data/
      manifest.py            # baca dan standarisasi manifest
      validate.py            # aturan validasi
      splits.py              # random, LOSO, lintas dataset, pemeriksa kebocoran
    preprocess.py
    features.py              # HOG
    train.py
    evaluate.py              # metrik dan skenario evaluasi
    report.py
    inference.py             # kelas Predictor
    cli.py
    api/
      main.py  schemas.py  errors.py
    demo/
      app.py
  notebooks/                 # eksplorasi saja, tidak dipakai produksi
  tests/                     # lihat dokumen Scenario Fixtures
```

## 4. Konfigurasi Default (`configs/default.yaml`)

```yaml
seed: 42
labels: [A,B,C,D,E,F,G,H,I,K,L,M,N,O,P,Q,R,S,T,U,V,W,X,Y]
preprocess:
  size: 64
  grayscale: true
  pad_to_square: true
hog:
  orientations: 9
  pixels_per_cell: [8, 8]
  cells_per_block: [2, 2]
  block_norm: L2-Hys
  transform_sqrt: false
svm:
  kernel: rbf
  grid:
    C: [0.25, 1, 4, 16, 64, 256, 1024]
    gamma: [0.000244, 0.000977, 0.003906, 0.015625, 0.0625, 0.25]
  class_weight: null
split:
  test_size: 0.2
  inner_cv_splits: 4
serve:
  max_upload_mb: 5
  default_top_k: 3
```

## 5. Aturan Kode (wajib)

- **Satu sumber praproses.** Fungsi praproses dan HOG yang sama dipakai untuk training dan inferensi. Jangan menduplikasi.
- **Tanpa kebocoran data.** `StandardScaler` berada di dalam `Pipeline` sehingga hanya di-fit pada data latih. Pemilihan C dan γ hanya memakai data latih (CV berkelompok).
- **Split berdasarkan penutur** untuk evaluasi utama; random split hanya sebagai pembanding dan harus diberi label jelas di laporan.
- **Seed di mana-mana** (NumPy, scikit-learn, split). Catat seed di `config.json`.
- **Type hints dan docstring** pada fungsi publik; tanpa angka ajaib (ambil dari konfigurasi).
- **Logging** dengan modul `logging`, bukan `print`. Jangan mencatat isi gambar.
- **Error** memakai exception khusus yang dipetakan ke kode error API.
- **Dilarang:** memilih parameter dengan data uji; mengutip akurasi random split sebagai hasil utama; meng-commit dataset atau model besar; menyajikan `score` sebagai kepastian mutlak.

## 6. Rencana Implementasi (T01–T14)

| Tugas | Isi | Terkait | Definition of Done |
| --- | --- | --- | --- |
| T01 | Inisialisasi repo, lockfile, ruff, pre-commit, Makefile | - | `make test` berjalan (boleh kosong) |
| T02 | Pemuat konfigurasi YAML bertipe | FR-10 | Konfigurasi tidak valid memunculkan error jelas |
| T03 | Ingest dan validasi manifest | FR-01, FR-02 | S-01 sampai S-04 lulus |
| T04 | Praproses (grayscale, pad ke persegi, resize) | FR-03 | H-01 sampai H-05 lulus |
| T05 | Ekstraksi HOG | FR-04 | H-06 sampai H-10 lulus |
| T06 | Splits: random, LOSO, lintas dataset, pemeriksa kebocoran | FR-06 | S-05 sampai S-08 lulus |
| T07 | Training dengan grid search dan refit | FR-05 | Model, `config.json`, `metrics.json` tersimpan |
| T08 | Evaluasi, metrik, confusion matrix, laporan | FR-06, FR-09 | S-09 sampai S-11 lulus; laporan dihasilkan |
| T09 | Baseline HOG+KNN dan pembanding CNN | R6 | Dilatih dan diuji pada split yang sama |
| T10 | `Predictor` (top-k, pengukuran waktu) | FR-07 | Mengembalikan label, skor, `inference_ms` |
| T11 | API FastAPI sesuai kontrak | FR-07 | A-01 sampai A-14 lulus |
| T12 | Demo Streamlit | FR-08 | U-01 sampai U-05 diverifikasi |
| T13 | Eksperimen ablasi HOG | R8 | Tabel hasil per konfigurasi |
| T14 | README, reproduksi dari awal | FR-10 | Orang lain dapat mengulang dari nol dengan perintah di README |

## 7. Potongan Kode Kunci

### 7.1 Praproses

```python
import cv2
import numpy as np

def to_gray_square(img: np.ndarray, size: int) -> np.ndarray:
    """Terima BGR/BGRA/gray (uint8). Keluaran uint8 (size, size)."""
    if img.ndim == 3 and img.shape[2] == 4:      # gabungkan alpha ke latar putih
        alpha = img[..., 3:4].astype(np.float32) / 255.0
        rgb = img[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        img = rgb.astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    s = max(h, w)
    top = (s - h) // 2
    left = (s - w) // 2
    img = cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left,
                             cv2.BORDER_REPLICATE)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
```

### 7.2 HOG

```python
from skimage.feature import hog

def extract_hog(gray: np.ndarray, cfg) -> np.ndarray:
    return hog(
        gray,
        orientations=cfg.orientations,
        pixels_per_cell=tuple(cfg.pixels_per_cell),
        cells_per_block=tuple(cfg.cells_per_block),
        block_norm=cfg.block_norm,
        transform_sqrt=cfg.transform_sqrt,
        feature_vector=True,
    ).astype(np.float32)
```

Untuk 64×64 dengan konfigurasi default, panjang vektor harus 1764 (tes H-07).

### 7.3 Pipeline dan grid search

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold

def make_pipeline(prob: bool = False) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", probability=prob, random_state=42)),
    ])

def fit_with_grid(X, y, groups, grid, n_splits):
    n_groups = len(set(groups))
    if n_groups >= 2:
        cv = GroupKFold(n_splits=min(n_splits, n_groups))
        fit_kwargs = {"groups": groups}
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        fit_kwargs = {}
    param_grid = {"svc__C": grid["C"], "svc__gamma": grid["gamma"]}
    gs = GridSearchCV(make_pipeline(prob=False), param_grid, cv=cv,
                      scoring="f1_macro", n_jobs=-1)
    gs.fit(X, y, **fit_kwargs)
    best = make_pipeline(prob=True)               # refit akhir dengan probabilitas
    best.set_params(svc__C=gs.best_params_["svc__C"],
                    svc__gamma=gs.best_params_["svc__gamma"])
    best.fit(X, y)
    return best, gs.best_params_, gs.best_score_
```

Grid search memakai `probability=False` agar cepat; hanya model akhir yang dilatih dengan `probability=True`. `SVC` secara internal memakai one-vs-one.

### 7.4 Leave-one-signer-out dan pemeriksa kebocoran

```python
from sklearn.model_selection import LeaveOneGroupOut

def loso_splits(y, groups):
    for tr, te in LeaveOneGroupOut().split(y, y, groups):
        assert set(groups[tr]).isdisjoint(groups[te]), "Kebocoran penutur"
        yield tr, te
```

Dataset yang tidak memiliki `signer_id`: hentikan dan tanyakan (jangan membuat penutur palsu).

### 7.5 API: penanganan error dan validasi unggahan

- Baca byte file; jika > `max_upload_mb`: 413 `IMAGE_TOO_LARGE`.
- Periksa **magic bytes** (JPEG `FF D8 FF`, PNG `89 50 4E 47`), bukan hanya `content-type`; selain itu 415 `UNSUPPORTED_MEDIA_TYPE`.
- `cv2.imdecode(..., cv2.IMREAD_UNCHANGED)` bernilai `None`: 400 `INVALID_IMAGE`.
- `top_k` di luar 1–5 atau `crop` tidak valid: 400 `INVALID_PARAMETER` (validasi manual, bukan 422 bawaan).
- Field `file` hilang: 422 `VALIDATION_ERROR` lewat handler `RequestValidationError` yang diubah ke format error kontrak.
- Middleware menambahkan `request_id` (UUID) dan header `X-Request-ID` pada semua respons.
- Muat model sekali saat startup (`lifespan`), bukan per permintaan. Bila gagal: 503 `MODEL_NOT_LOADED`.

### 7.6 Waktu inferensi

Ukur dengan `time.perf_counter()` hanya di sekitar praproses + HOG + prediksi, dan laporkan sebagai `inference_ms`.

## 8. Perintah (Makefile)

```makefile
setup:   ## pasang dependensi dari lockfile
ingest:  ## python -m sibi_hogsvm.cli ingest --config configs/default.yaml
train:   ## python -m sibi_hogsvm.cli train --config configs/default.yaml
eval:    ## python -m sibi_hogsvm.cli eval --scenario random|loso|cross
report:  ## python -m sibi_hogsvm.cli report
serve:   ## uvicorn sibi_hogsvm.api.main:app --reload
demo:    ## streamlit run src/sibi_hogsvm/demo/app.py
test:    ## pytest -q --cov=sibi_hogsvm
lint:    ## ruff check . && ruff format --check .
```

## 9. Format Hasil Eksperimen

Setiap eksperimen menambah satu baris ke `artifacts/reports/results.csv`:

| Kolom | Isi |
| --- | --- |
| `run_id` | Waktu dan hash konfigurasi |
| `dataset` | `sibi`, `asl_massey`, `surrey`, `synthetic` |
| `scenario` | `random`, `loso`, `cross` |
| `config_hash` | Hash konfigurasi HOG + SVM |
| `accuracy`, `macro_f1`, `top3_accuracy` | Metrik utama |
| `mean_ms`, `p95_ms` | Waktu inferensi per gambar |
| `seed` | Seed yang dipakai |

Laporkan rata-rata dan simpangan baku untuk skenario berulang. Headline hasil adalah `loso` atau `cross`, bukan `random`.

## 10. Checklist Sebelum Merge

- [ ] `make lint` dan `make test` lulus, cakupan modul inti ≥ 80%.
- [ ] Tidak ada dataset, model, atau kredensial di commit.
- [ ] Parameter baru ada di konfigurasi, bukan di kode.
- [ ] Perubahan API sudah tercermin di API Contract dan tes A-xx.
- [ ] Hasil dilaporkan dengan skenario evaluasi yang jelas (bukan hanya random split).
- [ ] README menjelaskan cara mengulang eksperimen dari awal.

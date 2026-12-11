# SIBI/ASL HOG-SVM

Klasifikasi alfabet isyarat statis SIBI/ASL dengan praproses HOG dan SVM RBF.
Huruf J dan Z tidak didukung karena bersifat dinamis.

## Setup

Python 3.11+ disarankan.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest -q
```

## Manifest

CSV wajib berisi kolom `path,label,signer_id,dataset`. `path` dapat relatif
terhadap lokasi manifest.

```powershell
sibi-hogsvm ingest manifes\manifest_dataset.csv
```

Dataset besar, model, cache fitur, dan hasil olahan tidak dimasukkan ke git.

### Unduh dataset Kaggle

Autentikasi Kaggle diperlukan. Konfigurasinya dapat memakai variabel
lingkungan `KAGGLE_USERNAME` dan `KAGGLE_KEY`, atau file otentikasi resmi
Kaggle pada lingkungan pengguna.

```powershell
python scripts\download_kaggle_dataset.py
```

Dataset di cache Kaggle dapat dinventarisasi dan dijadikan manifest standar:

```powershell
python scripts\prepare_sibi_dataset.py --input C:\lokasi\cache\dataset --output manifests\manifest_sibi.csv
```

Cache HOG dapat dibangun sekali lalu dipakai eksperimen berikutnya:

```powershell
python scripts\cache_hog_features.py --manifest manifests\manifest_sibi.csv --config configs\default.yaml
```

Dataset saat ini terinventarisasi sebanyak 5280 gambar SIBI. Manifest
menandai `signer_id=unknown`, sehingga LOSO tidak dapat dihitung secara sah
dan tidak boleh dilaporkan seolah-olah merupakan hasil lintas penutur.

Script tidak membuat `signer_id` palsu. Jika identitas penutur tidak dapat
ditemukan, manifest memakai `unknown` dan laporan menandai bahwa LOSO tidak
tersedia.

Dataset disimpan oleh KaggleHub di cache lokal dan tidak disalin atau
dikomit ke git. Jalankan dari folder proyek tanpa mengubah berkas asli.

## Training

```powershell
sibi-hogsvm train --manifest manifests\manifest_dataset.csv --config configs\default.yaml --output artifacts\models\hogsvm-sibi-64-v1
```

Model disimpan sebagai `model.joblib` beserta `config.json` dan `metrics.json`.
Gunakan LOSO sebagai evaluasi utama bila setiap gambar memiliki `signer_id`.
Skor random split hanya dilaporkan sebagai pembanding.

## Eksperimen ketat

```powershell
sibi-hogsvm cross --train-manifest manifests\manifest_sibi.csv --test-manifest manifests\manifest_asl.csv --train-dataset sibi --test-dataset asl
sibi-hogsvm baseline-knn --train-manifest manifests\manifest_sibi.csv --test-manifest manifests\manifest_asl.csv
sibi-hogsvm ablate --manifest manifests\manifest_sibi.csv --dataset sibi
sibi-hogsvm evaluate --manifest manifests\manifest_sibi.csv --seeds 42 43 44 --dataset sibi
```

Pembanding CNN kecil tersedia sebagai dependensi opsional:

```powershell
python -m pip install -e ".[cnn]"
sibi-hogsvm baseline-cnn --train-manifest manifests\manifest_sibi.csv --test-manifest manifests\manifest_asl.csv
```

Pilih `--architecture alexnet` atau `--architecture vgg16` untuk CNN.
Augmentasi konfigurabel melalui `augmentation` di YAML; flip horizontal
tersedia sebagai opsi (`horizontal_flip: true`) dan nonaktif secara default.

Setiap eksperimen menambahkan satu baris ke
`artifacts/reports/results.csv`. Generator data sintetis menghasilkan fixture
576 gambar deterministik untuk pengembangan dan tes:

```powershell
python tests\fixtures\generate_synthetic.py --out data\synthetic --seed 42
```

## API dan demo

```powershell
sibi-hogsvm api --host 127.0.0.1 --port 8000
streamlit run src\sibi_hogsvm\demo\app.py
python scripts\webcam_tts_demo.py        # demo desktop OpenCV + TTS
```

Kontrak endpoint tersedia di `API Contract SIBI ASL HOG-SVM Service.md`.

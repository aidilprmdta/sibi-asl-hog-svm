# SIBI/ASL HOG-SVM

Klasifikasi alfabet isyarat statis SIBI/ASL dengan praproses HOG dan SVM RBF.
Huruf J dan Z tidak didukung karena bersifat dinamis.

## Setup

Python 3.11+ disarankan.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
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

## API dan demo

```powershell
sibi-hogsvm api --host 127.0.0.1 --port 8000
streamlit run src\sibi_hogsvm\demo\app.py
```

Kontrak endpoint tersedia di `API Contract SIBI ASL HOG-SVM Service.md`.

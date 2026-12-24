# SIBI HOG-SVM

Klasifikasi alfabet isyarat statis SIBI dengan HOG dan SVM RBF, lengkap
dengan REST API dan demo webcam teks-ke-suara. Hanya 24 huruf statis
(A-I, K-Y); J dan Z dinamis dan tidak didukung.

Alur singkat: siapkan manifest lalu `make ingest` > `make train` > `make eval`
> `make report`, dan jalankan `make serve` + `make demo` untuk mencoba model.

## Prasyarat

1. Python 3.11+ (uji dengan `python --version`).
2. `make` (GNU Make). Windows: `winget install ezwinports.make` atau
   `choco install make`, lalu buka terminal baru.

Semua target `make` hanyalah pembungkus perintah Python. Bila `make` tidak
tersedia, jalankan padanannya langsung, mis.
`python -m sibi_hogsvm.cli train --manifest manifests/manifest_sibi2.csv`.

## Instalasi

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
make setup        # = python -m pip install -e ".[dev]"
```

Pembanding CNN (opsional, butuh torch): `python -m pip install -e ".[cnn]"`.
Demo live MediaPipe (opsional): `python -m pip install -e ".[live]"`.

## Data sintetis dan pengujian

`make test` menjalankan seluruh suite pytest, termasuk fixture sintetis
deterministik 576 gambar (3 penutur x 24 kelas x 8 sampel) yang dibuat otomatis
oleh `tests/conftest.py`.

```powershell
make test
```

Untuk membuat fixture secara manual dan memvalidasinya:

```powershell
python tests\fixtures\generate_synthetic.py --out data\synthetic --seed 42
python -m sibi_hogsvm.cli ingest data\synthetic\manifest_valid.csv
```

Keluaran: `manifest_valid.csv` (576 baris valid) plus tiga manifest negatif
(`manifest_bad_label.csv`, `manifest_duplicate.csv`,
`manifest_missing_file.csv`) untuk menguji penolakan validasi.

## Alur eksperimen dari nol

Manifest wajib berkolom `path,label,signer_id,dataset`; `path` boleh relatif
terhadap lokasi manifest.

1. **Siapkan data.** Pilih salah satu:
   - Dataset Mendeley SIBI #2 (DOI 10.17632/xdn2gj38xf.1, CC BY 4.0):
     unduh dari https://doi.org/10.17632/xdn2gj38xf.1 lalu jalankan
     `python scripts\prepare_sibi_dataset.py --input <folder hasil unduhan> --output manifests\manifest_sibi2.csv`.
   - Dataset Kaggle alternatif (tidak dipakai eksperimen utama):
     `python scripts\download_kaggle_dataset.py`, lalu
     `python scripts\prepare_sibi_dataset.py --input <cache> --output manifests\manifest_sibi.csv`.
   - Rekaman sendiri dengan `signer_id` terkontrol: lihat bagian
     [Perekam dataset](#perekam-dataset-per-penutur).

   Reproduksi eksperimen memakai `manifests/manifest_sibi2.csv`. Manifest lama
   `manifests/manifest_sibi.csv` adalah dataset alternatif/arsip, bukan manifest
   eksperimen utama (lihat `manifests/README.md`).
2. **Validasi manifest.** Cek label di luar 24 kelas, path ganda, file hilang,
   dan gambar tidak terbaca. Gagal dengan pesan yang menyebut baris.

   ```powershell
   make ingest
   ```

3. **Latih model.** Menyimpan `model.joblib`, `config.json`, dan
   `metrics.json` ke `artifacts/models/hogsvm-sibi-64-v1/`.

   ```powershell
   make train
   ```

4. **Evaluasi.** Random split dan LOSO berulang (3 seed) ditambahkan ke
   `artifacts/reports/results.csv`.

   ```powershell
   make eval
   ```

5. **Laporan.** Menulis ulang `results.csv` dengan baris ringkasan mean ± std
   dan membuat heatmap `artifacts/reports/confusion_matrix.png`.

   ```powershell
   make report
   ```

Variabel yang bisa di-override di setiap target:

```powershell
make train CONFIG=configs/ablation_hog.yaml
make eval MANIFEST=manifests/manifest_sibi2.csv RESULTS=artifacts/reports/results_sibi.csv
make report RESULTS=artifacts/reports/results_sibi.csv
make serve MODEL=artifacts/models/hogsvm-sibi-64-v1 PORT=8080
```

Default: `MANIFEST=manifests/manifest_sibi2.csv`,
`CONFIG=configs/default.yaml`, `MODEL=artifacts/models/hogsvm-sibi-64-v1`,
`RESULTS=artifacts/reports/results.csv`, `HOST=127.0.0.1`, `PORT=8000`.

### Catatan validitas

Dataset SIBI publik yang dipakai saat ini tidak mencantumkan identitas
penutur; seluruh manifest memakai `signer_id=unknown`. Pada kondisi itu LOSO
tidak sah sebagai klaim lintas penutur, dan `make eval` hanya melaporkan skor
random split sebagai pembanding. Jangan membuat `signer_id` palsu. Untuk klaim
lintas penutur, rekam data tambahan (bagian berikut) atau gunakan evaluasi
lintas dataset (`sibi-hogsvm cross`).

## Perekam dataset per penutur

`scripts/collect_dataset.py` merekam ROI tangan lewat webcam dengan
`signer_id` dan `dataset_name` terkontrol, menulis ke
`data/raw/{dataset}/{signer_id}/{huruf}/` untuk 24 kelas statis.

```powershell
python scripts\collect_dataset.py
python scripts\collect_dataset.py --dataset sibi_custom --signer signer_01 --mirror
```

Kontrol jendela: **SPACE** = burst 30 frame (jeda 100 ms, pindah ke huruf
berikutnya), **s** = satu foto, **n/p** = huruf berikutnya/sebelumnya,
**q** = keluar. Opsi lain: `--camera`, `--roi-size`, `--burst-count`,
`--burst-interval-ms`, `--consent y`. Setiap sesi menulis satu baris ke
`data/raw/{dataset}/consent_log.csv` tanpa data pribadi.

Di akhir sesi skrip membangun ulang `data/raw/{dataset}/manifest.csv` untuk
semua penutur di folder tersebut, sehingga langsung bisa dipakai:

```powershell
make ingest MANIFEST=data/raw/sibi_custom/manifest.csv
make train MANIFEST=data/raw/sibi_custom/manifest.csv
make eval MANIFEST=data/raw/sibi_custom/manifest.csv
```


## REST API

```powershell
make serve        # uvicorn, default http://127.0.0.1:8000
```

Endpoint: `GET /health`, `GET /v1/labels`, `GET /v1/models`,
`POST /v1/predict` (multipart `file`, `model_id`, `top_k`, `crop`).
Kontrak lengkap dan kode error ada di `API Contract SIBI ASL HOG-SVM Service.md`.

```powershell
curl.exe -F "file=@contoh.jpg" -F "top_k=3" http://127.0.0.1:8000/v1/predict
```

## Demo webcam live (teks-ke-suara)

Demo utama: deteksi tangan otomatis **MediaPipe Hands** (kotak mengikuti
tangan di mana saja, padding 20%) lalu **HOG + SVM** sebagai klasifier. Gestur
ditahan ~1.2 detik, huruf terkunci, masuk ke teks, dan langsung diucapkan
`AsyncTTSEngine` tanpa klik tombol. Tanpa tangan, layar menampilkan
`Menunggu tangan...` dan SVM tidak dipanggil.

```powershell
python -m pip install -e ".[live]"   # mediapipe + streamlit-webrtc
make demo                            # OpenCV live, target utama ~30 FPS
```

Model dimuat otomatis dari `artifacts/models/` (default
`hogsvm-sibi-64-v1`, atau `.joblib` terbaru). Bila belum ada, demo berhenti
dengan pesan `Jalankan make train`. Kontrol: `q` keluar, `m` mute, `1/2` mode
huruf/kata, SPASI spasi, BACKSPACE hapus huruf, `c` bersihkan, ENTER baca.

Demo web Streamlit memakai `webrtc_streamer` (bukan snapshot `camera_input`)
dengan pipeline yang sama di server:

```powershell
make demo-web                        # http://localhost:8501
```

`make demo-web` butuh `streamlit-webrtc`; bila belum terpasang, halaman
menampilkan perintah `python -m pip install -e ".[live]"` dan mode unggah
gambar tetap tersedia sebagai cadangan. API (`make serve`) hanya diperlukan
untuk mode unggah/uji `POST /v1/predict`; mode live memakai model lokal.


## Perintah eksperimen tambahan

```powershell
sibi-hogsvm cross --train-manifest manifests\manifest_sibi2.csv --test-manifest manifests\manifest_asl.csv --train-dataset sibi --test-dataset asl
sibi-hogsvm baseline-knn --train-manifest manifests\manifest_sibi2.csv --test-manifest manifests\manifest_asl.csv
sibi-hogsvm ablate --manifest manifests\manifest_sibi2.csv --dataset sibi
sibi-hogsvm baseline-cnn --train-manifest manifests\manifest_sibi2.csv --test-manifest manifests\manifest_asl.csv
python scripts\cache_hog_features.py --manifest manifests\manifest_sibi2.csv --config configs\default.yaml
python scripts\visualize_pipeline.py --image contoh.png
```

Augmentasi dikonfigurasi lewat `augmentation` di YAML (nonaktif default;
`horizontal_flip` tersedia sebagai opsi).

## Struktur singkat

```text
src/sibi_hogsvm/     CLI, config, train/eval/report, API, demo Streamlit
src/preprocessing/   loader, HOG, augmentasi
scripts/             unduh/inventaris dataset, perekam, cache, demo webcam
manifests/           manifest eksperimen (manifest_sibi2.csv) + catatan README
docs/                LAPORAN_AKADEMIS.md (salinan laporan)
configs/             default.yaml, ablation_hog.yaml
tests/               suite pytest + fixture sintetis
artifacts/           model, metrik, laporan (tidak masuk git)
```

Dataset besar, model, dan hasil olahan tidak dimasukkan ke git. Laporan akademis
tersedia di `docs/LAPORAN_AKADEMIS.md` (salinan dari
`artifacts/reports/LAPORAN_AKADEMIS.md`).


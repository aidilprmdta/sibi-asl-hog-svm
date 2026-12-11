# Scenario Fixtures: Data dan Skenario Uji (v0.3)

Dokumen ini mendefinisikan data uji sintetis, *golden fixtures*, skenario pengujian otomatis (`pytest`), serta kriteria lulus agar *pipeline* HOG-SVM, REST API, dan modul *real-time* teks-ke-suara (TTS) dapat diuji tanpa bergantung pada dataset asli maupun perangkat keras kamera/speaker fisik saat CI.

---

## 1. Prinsip Pengujian

* **Isolasi Dataset:** Tes unit dan integrasi **tidak boleh** bergantung pada dataset SIBI/ASL asli (besar, berlisensi). Gunakan dataset sintetis deterministik (`seed=42`).
* **Pembuatan Dinamis:** Berkas uji berukuran besar (mis. berkas $> 5$ MB untuk uji batas unggahan) dibuat sementara saat tes berjalan (`tmp_path` di `pytest`), tidak di-*commit* ke repositori.
* **Mocking Perangkat Keras:** Pengujian TTS (`pyttsx3`) dan kamera pada lingkungan otomatis menggunakan *mock/stub* agar tidak gagal di server *headless* (tanpa *sound card* atau webcam).
* **Golden Fixtures:** Hasil emas (*golden*) dibekukan sekali dari eksekusi yang telah diverifikasi manual dan hanya boleh diubah dengan alasan tertulis di pesan *commit*.

---

## 2. Struktur Folder Pengujian

```text
tests/
  conftest.py                    # Fixture Pytest global (TestClient, mock TTS, model sintetis)
  fixtures/
    generate_synthetic.py        # Generator dataset sintetis 576 citra (24 kelas x 3 signer x 8)
    manifests/
      manifest_valid.csv
      manifest_bad_label.csv     # Berisi label terlarang J dan Z
      manifest_duplicate.csv     # Berisi path ganda
      manifest_missing_file.csv  # Berisi path yang tidak ada
    images/
      ok_L.png  ok_L.jpg  rgba.png  gray.png
      nonsquare_100x200.png  tiny_8x8.png  blank_white.png
      corrupt.png  not_image.txt  anim.gif
    golden/
      hog_const_64.npy
      hog_edge_64.npy
      metrics_3class.json
  test_data_and_eval.py          # Skenario S-01 s.d. S-11
  test_preprocessing_hog.py      # Skenario H-01 s.d. H-10
  test_api.py                    # Skenario A-01 s.d. A-18
  test_realtime_tts.py           # Skenario T-01 s.d. T-05 (Temporal Stabilizer & TTS Worker)
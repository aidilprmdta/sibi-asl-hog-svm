# Target utama SIBI/ASL HOG-SVM. Override variabel lewat CLI, mis.
# make train CONFIG=configs/ablation_hog.yaml
PY ?= python
MANIFEST ?= manifests/manifest_sibi.csv
CONFIG ?= configs/default.yaml
MODEL ?= artifacts/models/hogsvm-sibi-64-v1
RESULTS ?= artifacts/reports/results.csv
HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: setup ingest train eval report serve demo test lint

setup:
	$(PY) -m pip install -e ".[dev]"

ingest:
	$(PY) -m sibi_hogsvm.cli ingest $(MANIFEST)

train:
	$(PY) -m sibi_hogsvm.cli train --manifest $(MANIFEST) --config $(CONFIG) --output $(MODEL)

eval:
	$(PY) -m sibi_hogsvm.cli evaluate --manifest $(MANIFEST) --config $(CONFIG) --results $(RESULTS)

report:
	mkdir -p artifacts/reports
	$(PY) -m sibi_hogsvm.cli evaluate --manifest $(MANIFEST) --config $(CONFIG) --results $(RESULTS) > artifacts/reports/evaluate.json

serve:
	$(PY) -m sibi_hogsvm.cli api --host $(HOST) --port $(PORT) --model $(MODEL)/model.joblib --config $(CONFIG)

demo:
	$(PY) -m streamlit run src/sibi_hogsvm/demo/app.py

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests

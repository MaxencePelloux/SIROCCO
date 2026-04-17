# Makefile
# Orchestrates the full GEC morphology pipeline.
#
# Typical usage:
#   make manifest          # build slide manifest
#   make labels            # derive GEC labels (mock by default)
#   make preprocess        # tile WSIs with LazySlide
#   make features          # extract UNI2-h embeddings
#   make batch-correction  # ComBat harmonization + TSS audit (module 03.5)
#   make splits            # 5-fold CV splits
#   make train-all         # train all 3 models × 5 folds
#   make evaluate          # aggregate metrics + DeLong + calibration
#   make pipeline          # run everything in order
#
# Override config:
#   make features CONFIG=config/chuga.yaml

CONFIG ?= config/tcga_coad.yaml
SMOKE_CONFIG ?= config/iric.yaml
PY ?= python
MODELS := clam mamba_2d gat
FOLDS := 0 1 2 3 4

# Absolute paths for smoke-clean target (iric layout).
SMOKE_DURABLE := /u/trinhvq/Documents/maxencepelloux/SIROCCO/data/gec_morphology
SMOKE_SCRATCH := /export/home/scratch/pellouxp/gec_morphology
SMOKE_RESULTS := /u/trinhvq/Documents/maxencepelloux/SIROCCO/results
SMOKE_ALLOWLIST := $(SMOKE_DURABLE)/gdc_manifest_smoke.txt
# Override these from the command line to switch smoke between mock (fast
# default) and real (iab_xlsx + ComBat) workflows:
#   make smoke SMOKE_LABELS_SOURCE=iab_xlsx SMOKE_BATCH_CORRECTION=true
SMOKE_LABELS_SOURCE ?= mock
SMOKE_BATCH_CORRECTION ?= false

.PHONY: manifest labels preprocess features batch-correction splits train-all evaluate pipeline test clean \
        smoke smoke-check smoke-clean

manifest:
	$(PY) scripts/00_setup_manifest.py --config $(CONFIG)

labels: manifest
	$(PY) scripts/01_derive_labels.py --config $(CONFIG)

preprocess: manifest
	$(PY) scripts/02_preprocess_wsi.py --config $(CONFIG)

features: preprocess
	$(PY) scripts/03_extract_features.py --config $(CONFIG) --skip-existing

batch-correction: features
	$(PY) scripts/03_5_batch_correction.py --config $(CONFIG)

splits: labels
	$(PY) scripts/04_make_splits.py --config $(CONFIG)

train-all: batch-correction splits
	@for model in $(MODELS); do \
	  for fold in $(FOLDS); do \
	    echo "=== Training $$model fold $$fold ==="; \
	    $(PY) scripts/05_train.py --config $(CONFIG) --model $$model --fold $$fold; \
	  done; \
	done

evaluate: train-all
	$(PY) scripts/06_evaluate.py --config $(CONFIG)

pipeline: manifest labels preprocess features batch-correction splits train-all evaluate

test:
	pytest tests/ -v

clean:
	rm -rf /data/gec_morphology/processed /data/gec_morphology/models \
	       /data/gec_morphology/results /data/gec_morphology/logs

# ---- Smoke test (10-slide end-to-end validation on iric) ----
# Runs modules 00 -> 06 with batch correction disabled, 1 model (CLAM),
# 1 fold, 5 epochs. Uses mock labels so the IAB xlsx TSV is not required.
# Assumes the 10 SVS files are already present under $(SMOKE_SCRATCH)/wsi/.

smoke-check:
	$(PY) -c "from omegaconf import OmegaConf; cfg = OmegaConf.load('$(SMOKE_CONFIG)'); print('smoke CONFIG=$(SMOKE_CONFIG) root=' + cfg.paths.root)"

smoke: smoke-check
	$(PY) scripts/00_setup_manifest.py --config $(SMOKE_CONFIG) \
	    --override preprocessing.slide_allowlist=$(SMOKE_ALLOWLIST)
	$(PY) scripts/01_derive_labels.py --config $(SMOKE_CONFIG) \
	    --override labels.source=$(SMOKE_LABELS_SOURCE) preprocessing.slide_allowlist=$(SMOKE_ALLOWLIST)
	$(PY) scripts/02_extract_features_trident.py --config $(SMOKE_CONFIG) \
	    --override preprocessing.slide_allowlist=$(SMOKE_ALLOWLIST)
ifeq ($(SMOKE_BATCH_CORRECTION),true)
	$(PY) scripts/03_5_batch_correction.py --config $(SMOKE_CONFIG) \
	    --override batch_correction.enabled=true preprocessing.slide_allowlist=$(SMOKE_ALLOWLIST)
endif
	$(PY) scripts/04_make_splits.py --config $(SMOKE_CONFIG) \
	    --override preprocessing.slide_allowlist=$(SMOKE_ALLOWLIST) \
	    splits.stratify_by=[gec_status]
	$(PY) scripts/05_train.py --config $(SMOKE_CONFIG) --model clam --fold 0 \
	    --override training.max_epochs=5 batch_correction.enabled=$(SMOKE_BATCH_CORRECTION) preprocessing.slide_allowlist=$(SMOKE_ALLOWLIST)
	$(PY) scripts/06_evaluate.py --config $(SMOKE_CONFIG) \
	    --override preprocessing.slide_allowlist=$(SMOKE_ALLOWLIST)
	@echo "=== smoke done (labels=$(SMOKE_LABELS_SOURCE), batch_correction=$(SMOKE_BATCH_CORRECTION)) ==="

# Explicit, idempotent removal of smoke outputs. No rm -rf on user-home roots.
smoke-clean:
	@echo "=== removing smoke outputs ==="
	rm -f $(SMOKE_DURABLE)/slide_manifest.parquet
	rm -f $(SMOKE_DURABLE)/slide_manifest_all.parquet
	rm -f $(SMOKE_DURABLE)/slide_manifest.qc.json
	rm -f $(SMOKE_DURABLE)/manifest_dropped_slides.csv
	rm -f $(SMOKE_DURABLE)/labels.parquet
	rm -f $(SMOKE_DURABLE)/labels.qc.json
	rm -f $(SMOKE_DURABLE)/splits.parquet
	rm -f $(SMOKE_DURABLE)/splits.qc.json
	rm -f $(SMOKE_SCRATCH)/processed/tile_manifest.parquet
	find $(SMOKE_SCRATCH)/features -maxdepth 1 -name '*.h5' -delete 2>/dev/null || true
	find $(SMOKE_SCRATCH)/features_corrected -maxdepth 1 -name '*.h5' -delete 2>/dev/null || true
	find $(SMOKE_SCRATCH)/cache -maxdepth 1 -mindepth 1 -exec rm -rf {} + 2>/dev/null || true
	rm -rf $(SMOKE_RESULTS)/checkpoints/clam_fold0
	rm -f $(SMOKE_RESULTS)/metrics/02_preprocessing.qc.json
	rm -f $(SMOKE_RESULTS)/metrics/03_features.qc.json
	rm -f $(SMOKE_RESULTS)/metrics/03_5_batch_audit.json
	@echo "smoke-clean done"

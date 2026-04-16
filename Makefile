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
PY ?= python
MODELS := clam mamba_2d gat
FOLDS := 0 1 2 3 4

.PHONY: manifest labels preprocess features batch-correction splits train-all evaluate pipeline test clean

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

#!/bin/bash
# scripts/run_full.sh
#
# Full TCGA-COAD pipeline end-to-end on iric. Assumes:
#   - wsi_dir contains only slides with valid MPP (17 sans-MPP moved aside).
#   - Trident env sirocco-trident is set up (see docs/DEPLOYMENT.md).
#   - clinical.tsv, gec_labels_iab_normalized.tsv, gdc_manifest_full.txt
#     are present under data/gec_morphology/.
#
# Budget: ~14-16h cold cache, ~3-4h if trident_output is partially warm.
# Stops on first failure (set -e). Logs to results/metrics/full_run_<ts>.log.

set -euo pipefail

cd /u/trinhvq/Documents/maxencepelloux/SIROCCO
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sirocco

LOGDIR=/u/trinhvq/Documents/maxencepelloux/SIROCCO/results/metrics
mkdir -p "$LOGDIR"
TS=$(date +%Y%m%d_%H%M%S)
LOG="$LOGDIR/full_run_${TS}.log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

log "=== full_run start; TS=$TS; PID=$$ ==="
log "=== Module 00 — setup manifest ==="
python scripts/00_setup_manifest.py --config config/iric.yaml 2>&1 | tee -a "$LOG"

log "=== Module 01 — derive labels (iab_xlsx) ==="
python scripts/01_derive_labels.py --config config/iric.yaml \
    --override labels.source=iab_xlsx 2>&1 | tee -a "$LOG"

log "=== Module 02 — Trident (seg + coords + features) ==="
python scripts/02_extract_features_trident.py --config config/iric.yaml 2>&1 | tee -a "$LOG"

log "=== Module 03.5 — ComBat batch correction ==="
python scripts/03_5_batch_correction.py --config config/iric.yaml \
    --override batch_correction.enabled=true 2>&1 | tee -a "$LOG"

log "=== Module 04 — splits (composite stratification) ==="
python scripts/04_make_splits.py --config config/iric.yaml 2>&1 | tee -a "$LOG"

log "=== Module 05 — training (3 models x 5 folds) ==="
for MODEL in clam mamba_2d gat; do
    for FOLD in 0 1 2 3 4; do
        log "  training $MODEL fold $FOLD"
        python scripts/05_train.py --config config/iric.yaml \
            --model "$MODEL" --fold "$FOLD" 2>&1 | tee -a "$LOG"
    done
done

log "=== Module 06 — evaluate ==="
python scripts/06_evaluate.py --config config/iric.yaml 2>&1 | tee -a "$LOG"

log "=== full_run DONE ==="

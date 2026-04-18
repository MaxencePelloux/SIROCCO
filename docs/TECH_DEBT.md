# Technical debt backlog

Items identified during development, tracked with a trigger ("when to fix") rather than a deadline.

## Before full TCGA-COAD training run

- [ ] **B4** — Strengthen patient leakage check in `run_qc`. Current check uses `train_mask.sum() + val_mask.sum() == len(merged)`; replace with set-intersection check identical to `test_no_patient_leakage_across_folds`. The strong guarantee should live in production code, not only in the test suite.
- [ ] **B5** — Audit dropped patients in `make_splits`. Add `metrics["dropped_patients"] = {"only_in_labels": N, "only_in_manifest": M, "excluded_by_slide_type": K, "excluded_by_sample_type": L}` to the QC output so that patient exclusions are traceable post-hoc.
- [ ] **B15** — `run_qc` in `02_preprocess_wsi.py` crashes with `KeyError: 'n_tiles'` when all slides fail (empty summaries list after filtering `error` entries). Fixed by guarding the empty case; the same pattern should be audited across all `run_qc` functions in other modules for robustness to degenerate inputs.
- [ ] **B16** — `make smoke` uses `--limit 10` which picks the first 10 alphabetical DX tumor slides found in the manifest, ignoring the stratified selection produced by `scripts/utils/sample_smoke_manifest.py`. When the full cohort download runs in parallel, the smoke no longer exercises the intended TSS × GEC stratification. Adapt smoke target to accept a slide_id allowlist derived from `gdc_manifest_smoke.txt`.
- [x] **B17 (CLOSED)** — `lazyslide 0.10.1` did not apply `target_mpp` during tiling; every slide fell back to level 0 native MPP (~0.25) instead of the configured 0.5. Resolved by replacing modules 02+03 with a Trident dispatcher (see `scripts/02_extract_features_trident.py`). Trident honors `--mag` correctly: the per-slide h5 `patches` attrs include `patch_size_level0` scaled relative to `level0_magnification`, confirming the target resolution is respected. Cross-cohort coherence on CHUGA (different scanner) now relies on Trident's MPP handling, not our code.

   **Historical note.** The pipeline initially used LazySlide (v0.10.x) for WSI preprocessing. Migration to Trident (Mahmood Lab) at commit `de3429c` was triggered by an unstable LazySlide API (the `target_mpp` argument was silently ignored). The migration was lossless functionally and improved reproducibility (Trident SHA pinning, test coverage preserved). LazySlide is no longer a runtime dependency.
- [x] **B19 (CLOSED, misdiagnosis)** — Downgrading `lazyslide` to 0.9.5 did not resolve the `'WSIData' object has no attribute 'sdata'` error, and the initial reading blamed a `wsidata` API regression. A source-level scan across `wsidata` 0.1.0–0.10.1 and `lazyslide` 0.8–0.10.1 showed that the `.sdata` attribute existed only in `wsidata 0.1.0`, and no shipped `lazyslide` version references it. The original code in `scripts/02_preprocess_wsi.py:84` was simply wrong — `wsi.sdata["tiles"]` was never a valid API. The correct accessor is `wsi.shapes["tiles"]`. Fixed on `lazyslide 0.10.1` with the `>=0.8,<1.0` soft cap restored. No pivot to an openslide-direct tiler needed.

## Before CHUGA external validation

- [ ] **B7** — Detect and warn on discordant `stage_uicc` across slides of the same patient in `build_strata`. Currently `drop_duplicates(keep='first')` silently picks one. Log a warning and include the discrepancy count in `metrics`.
- [ ] **B8** — Handle `gec_positive` NaN explicitly in `build_strata`. Current `.astype(str)` produces the literal string "nan" as a stratum name, indistinguishable from a legitimate category. Either raise on NaN or route to an explicit `"unknown"` stratum with a warning.
- [ ] **B9** — `stage_uicc` regex extraction `r"([IVX]+)"` silently maps non-Roman stages (e.g. "Stage 0") to `"unknown"`. Warn when any input fails to match and is bucketed as unknown.

## No deadline (longevity)

- [ ] **B3** — Unify warning emission in `run_qc`. Currently mixes `logger.warning` (stdlib logging) and `warnings.warn` (stdlib warnings). These have different lifecycles and capture semantics. Align on a single idiom, consistent with the rest of the codebase.
- [ ] **B6** — Add explicit parquet schema validation at the top of `make_splits`. Currently missing columns surface as cryptic KeyErrors deep inside `build_strata`. Check for `patient_id`, `gec_positive` in labels and `slide_id`, `slide_type`, `sample_type`, `stage_uicc` in manifest.
- [ ] **B11** — Remove or implement the stale `biospecimen_tsv` reference in `scripts/00_setup_manifest.py`. The module docstring (~line 14) lists `biospecimen_tsv` as an input, but the code never loads it. Decide between implementing biospecimen merge (to carry `mmr_status`, `kras_status`, `braf_status`) or cleaning the docstring.
- [ ] **B12** — `huggingface-hub>=1.0` deprecates the `huggingface-cli` command in favor of `hf`. No reference in the current codebase, but any external deployment / onboarding doc still saying `huggingface-cli whoami` should be updated to `hf auth whoami` before it drifts out of sync.
- [ ] **B22** — `tumor_grade` is 100% NaN in the current GDC 2026 TCGA-COAD clinical export. If grade becomes available in a future export, no code change needed (already captured by `load_clinical`), but re-check coverage before running analyses that depend on it.
- [ ] **B23** — `load_clinical` dedup keeps the first row arbitrarily when a patient has multiple GDC rows. Currently warn-only on `stage_uicc` divergence. For TCGA-COAD this is safe (single diagnosis per case) but could hide data issues in other cohorts (multi-diagnosis patients). Consider an explicit aggregation policy (most-advanced-stage? most-recent?) if this becomes a real issue.

## By design (not bugs)

- **B10** — Filter `slide_type == 'DX' AND sample_type == 'tumor'` hardcoded in `make_splits`. Intentional (TS/BS slides excluded per CLAUDE.md principle), but not configurable. If future projects need a different filter, make this a config parameter.

## Architecture decisions

- [x] **B24 (CLOSED, obsolete)** — k-NN replacement for `build_spatial_edges` in GAT. Originally raised when GAT fold 0 OOM'd at the full-run (15.11 GiB allocation in pairwise chebyshev). Solution would have been a `sklearn.neighbors.NearestNeighbors` k=8 lookup, reducing memory from O(N²) to O(N·k). **Obsolete:** GAT was deprecated for SIROCCO (see B26) before this fix landed; if reactivated, the k-NN refactor remains the right pattern but should be paired with a C3PRO-style cluster-level redesign (B27) rather than ported as-is.
- [x] **B25 (CLOSED)** — Module 06 was missing two outputs documented in its docstring: bootstrap CI (resolved with `results/bootstrap_ci.parquet`) and calibration curves (resolved with `results/calibration_curves.parquet`). Plot generation kept out of 06 — handled by a separate downstream script.
- [ ] **B26** — `src/gec_morphology/models/_legacy_gat.py` is preserved for reference but not in the active pipeline. If reactivated, first align the design with C3PRO's cluster-level pattern (cell-centered tiles, global K-Means clustering across slides, aggregator over cluster composition vectors) — the current tile-level k-NN spatial-edge implementation diverges from that pattern and would require a from-scratch redesign.
- [ ] **B27** — Opportunity: port C3PRO's cluster-level aggregation pattern to SIROCCO as a complementary aggregator alongside CLAM and 2DMamba. Would require: CellViT-SAM cell-centered tiling, global K-Means clustering across all 442 slides, and a new aggregator module over cluster composition vectors. Estimated 2-3 days of work. Could strengthen the narrative unity between the PDAC (C3PRO) and COAD (SIROCCO) publications.

## Trident integration

- [ ] **B20 (upgrade protocol)** — The Trident clone at `external/trident/` is pinned to a specific upstream commit and gitignored. The install step (`pip install -e external/trident`) + `torch==2.5.1+cu124` force-reinstall is documented in `docs/DEPLOYMENT.md`.

   **Current pinned SHA:** `78d7002f1f8087edb8f18a067be92897b4ac0e8e` (observed 2026-04-17).

   To upgrade: `cd external/trident && git pull`, rerun the smoke end-to-end, confirm the per-slide h5 schema is unchanged (`features` (N, 1536) float32, `coords` (N, 2) int64, attrs including `level0_magnification`/`target_magnification`/`patch_size_level0`), update this SHA and `requirements-trident.txt`.
- [x] **B21 (CLOSED)** — Resolved via `scripts/utils/audit_slide_mpp.py` (C-bis.1), sampler filtering via `--mpp-audit-csv` in `scripts/utils/sample_smoke_manifest.py` (C-bis.2), and a defensive filter in `scripts/00_setup_manifest.py` driven by `preprocessing.require_valid_mpp` (C-bis.3). Slides without MPP are now excluded at both sampling time and manifest time. 17 slides out of 459 (3.7%) lack MPP metadata — all TSS 'AA', file size 7-13 MB, 2-level pyramid, suggesting an early TCGA under-scanning batch. The 442 remaining slides are used for analysis. No TSS representation bias introduced by this exclusion (TSS AA retains 156 valid slides, still the most represented TSS in the cohort).

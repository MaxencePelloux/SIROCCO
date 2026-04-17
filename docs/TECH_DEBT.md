# Technical debt backlog

Items identified during development, tracked with a trigger ("when to fix") rather than a deadline.

## Before full TCGA-COAD training run

- [ ] **B4** — Strengthen patient leakage check in `run_qc`. Current check uses `train_mask.sum() + val_mask.sum() == len(merged)`; replace with set-intersection check identical to `test_no_patient_leakage_across_folds`. The strong guarantee should live in production code, not only in the test suite.
- [ ] **B5** — Audit dropped patients in `make_splits`. Add `metrics["dropped_patients"] = {"only_in_labels": N, "only_in_manifest": M, "excluded_by_slide_type": K, "excluded_by_sample_type": L}` to the QC output so that patient exclusions are traceable post-hoc.
- [ ] **B15** — `run_qc` in `02_preprocess_wsi.py` crashes with `KeyError: 'n_tiles'` when all slides fail (empty summaries list after filtering `error` entries). Fixed by guarding the empty case; the same pattern should be audited across all `run_qc` functions in other modules for robustness to degenerate inputs.
- [ ] **B16** — `make smoke` uses `--limit 10` which picks the first 10 alphabetical DX tumor slides found in the manifest, ignoring the stratified selection produced by `scripts/utils/sample_smoke_manifest.py`. When the full cohort download runs in parallel, the smoke no longer exercises the intended TSS × GEC stratification. Adapt smoke target to accept a slide_id allowlist derived from `gdc_manifest_smoke.txt`.
- [ ] **B17 (BLOCKING for full TCGA-COAD run)** — `lazyslide 0.10.1` does not apply `target_mpp` during tiling: warnings "mpp is not available, use level X" appear for every slide, and tiles are extracted at the native pyramid level 0 (typically 0.25 MPP = 40x) instead of the configured `target_mpp: 0.5` (20x equivalent).

   Our code reads MPP correctly via `wsi.properties.mpp`, but lazyslide's internal tiling (`_tissue.py:259`, `core.py:643`) uses a separate state that is not populated by `open_wsi`.

   Impact:
   - Intra-study coherence: preserved (all slides fall back to level 0, same effective MPP within TCGA-COAD).
   - Cross-cohort coherence: BROKEN if CHUGA validation uses a scanner with different native MPP (e.g., Hamamatsu at 0.23 vs Aperio at 0.25). Feature comparability would be compromised.

   Must fix before full training run. Options:
   1. Upstream fix in lazyslide 0.10.2+ (preferred, monitor releases).
   2. Workaround: bypass lazyslide tiling, implement custom tiler reading MPP via openslide directly.
   3. Pin lazyslide to 0.9.x if 0.9.x applied target_mpp correctly (to verify).

   Currently accepted for smoke validation (infrastructure only, not for methodological results).
- [ ] **B19 (PIVOT REQUIRED)** — `lazyslide 0.9.5` also fails the smoke with `'WSIData' object has no attribute 'sdata'`, identical to 0.10.1. Root cause: `wsidata` is a separate PyPI package from `lazyslide`; the `WSIData` class and its `.sdata`/`.shapes`/etc. attributes are owned by `wsidata`, not `lazyslide`. Downgrading `lazyslide` alone does not revert the API. To fully roll back to a pre-shapes API, both packages would need to be pinned, which contradicts the no-version-bashing constraint.

   Conclusion: pivot to an openslide-direct tiler. Replace `lazyslide`-based tile discovery + tissue detection + tile reading in `scripts/02_preprocess_wsi.py` with direct `openslide.OpenSlide` calls. Keep blur QC and QC reporting untouched. Downstream modules that read the zarr cache (`cfg.paths.wsi_cache`, consumed by `scripts/03_extract_features.py`) will need either a compatible cache layout or a direct-SVS code path.

## Before CHUGA external validation

- [ ] **B7** — Detect and warn on discordant `stage_uicc` across slides of the same patient in `build_strata`. Currently `drop_duplicates(keep='first')` silently picks one. Log a warning and include the discrepancy count in `metrics`.
- [ ] **B8** — Handle `gec_positive` NaN explicitly in `build_strata`. Current `.astype(str)` produces the literal string "nan" as a stratum name, indistinguishable from a legitimate category. Either raise on NaN or route to an explicit `"unknown"` stratum with a warning.
- [ ] **B9** — `stage_uicc` regex extraction `r"([IVX]+)"` silently maps non-Roman stages (e.g. "Stage 0") to `"unknown"`. Warn when any input fails to match and is bucketed as unknown.

## No deadline (longevity)

- [ ] **B3** — Unify warning emission in `run_qc`. Currently mixes `logger.warning` (stdlib logging) and `warnings.warn` (stdlib warnings). These have different lifecycles and capture semantics. Align on a single idiom, consistent with the rest of the codebase.
- [ ] **B6** — Add explicit parquet schema validation at the top of `make_splits`. Currently missing columns surface as cryptic KeyErrors deep inside `build_strata`. Check for `patient_id`, `gec_positive` in labels and `slide_id`, `slide_type`, `sample_type`, `stage_uicc` in manifest.
- [ ] **B11** — Remove or implement the stale `biospecimen_tsv` reference in `scripts/00_setup_manifest.py`. The module docstring (~line 14) lists `biospecimen_tsv` as an input, but the code never loads it. Decide between implementing biospecimen merge (to carry `mmr_status`, `kras_status`, `braf_status`) or cleaning the docstring.
- [ ] **B12** — `huggingface-hub>=1.0` deprecates the `huggingface-cli` command in favor of `hf`. No reference in the current codebase, but any external deployment / onboarding doc still saying `huggingface-cli whoami` should be updated to `hf auth whoami` before it drifts out of sync.

## By design (not bugs)

- **B10** — Filter `slide_type == 'DX' AND sample_type == 'tumor'` hardcoded in `make_splits`. Intentional (TS/BS slides excluded per CLAUDE.md principle), but not configurable. If future projects need a different filter, make this a config parameter.

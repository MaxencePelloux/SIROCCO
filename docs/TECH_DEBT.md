# Technical debt backlog

Items identified during development, tracked with a trigger ("when to fix") rather than a deadline.

## Before full TCGA-COAD training run

- [ ] **B4** — Strengthen patient leakage check in `run_qc`. Current check uses `train_mask.sum() + val_mask.sum() == len(merged)`; replace with set-intersection check identical to `test_no_patient_leakage_across_folds`. The strong guarantee should live in production code, not only in the test suite.
- [ ] **B5** — Audit dropped patients in `make_splits`. Add `metrics["dropped_patients"] = {"only_in_labels": N, "only_in_manifest": M, "excluded_by_slide_type": K, "excluded_by_sample_type": L}` to the QC output so that patient exclusions are traceable post-hoc.

## Before CHUGA external validation

- [ ] **B7** — Detect and warn on discordant `stage_uicc` across slides of the same patient in `build_strata`. Currently `drop_duplicates(keep='first')` silently picks one. Log a warning and include the discrepancy count in `metrics`.
- [ ] **B8** — Handle `gec_positive` NaN explicitly in `build_strata`. Current `.astype(str)` produces the literal string "nan" as a stratum name, indistinguishable from a legitimate category. Either raise on NaN or route to an explicit `"unknown"` stratum with a warning.
- [ ] **B9** — `stage_uicc` regex extraction `r"([IVX]+)"` silently maps non-Roman stages (e.g. "Stage 0") to `"unknown"`. Warn when any input fails to match and is bucketed as unknown.

## No deadline (longevity)

- [ ] **B3** — Unify warning emission in `run_qc`. Currently mixes `logger.warning` (stdlib logging) and `warnings.warn` (stdlib warnings). These have different lifecycles and capture semantics. Align on a single idiom, consistent with the rest of the codebase.
- [ ] **B6** — Add explicit parquet schema validation at the top of `make_splits`. Currently missing columns surface as cryptic KeyErrors deep inside `build_strata`. Check for `patient_id`, `gec_positive` in labels and `slide_id`, `slide_type`, `sample_type`, `stage_uicc` in manifest.

## By design (not bugs)

- **B10** — Filter `slide_type == 'DX' AND sample_type == 'tumor'` hardcoded in `make_splits`. Intentional (TS/BS slides excluded per CLAUDE.md principle), but not configurable. If future projects need a different filter, make this a config parameter.

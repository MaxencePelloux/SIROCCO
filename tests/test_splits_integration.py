"""
tests/test_splits_integration.py

Integration tests for scripts/04_make_splits.py focused on the core
methodological guarantee: patient-level k-fold splits with no leakage across
folds. These tests operationalize the CLAUDE.md principle 4
("Patient-level splits, always") and the hard gate from CLAUDE.md principle 3
("patient leakage raises").

Scope: split invariants and their corollaries. Out-of-scope checks
(feature extraction, model training, batch correction) belong elsewhere.

Dataset: synthetic labels + manifest DataFrames produced by
make_synthetic_labels_and_manifest, matching the real pipeline schemas
documented in CLAUDE.md (labels.parquet and slide_manifest.parquet).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf


# --- importlib helper for scripts with leading-digit filenames ---
# Scripts named "NN_*.py" cannot be imported via standard syntax; use importlib.

def _import_04_make_splits():
    """Import scripts/04_make_splits.py via importlib (stem starts with digit)."""
    import importlib.util
    script = (
        Path(__file__).resolve().parent.parent
        / "scripts" / "04_make_splits.py"
    )
    if not script.exists():
        raise FileNotFoundError(
            f"Expected script file missing: {script}. "
            f"Cannot run tests that depend on scripts/04_make_splits.py."
        )
    spec = importlib.util.spec_from_file_location("make_splits", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- Synthetic fixtures ---

def make_synthetic_labels_and_manifest(
    n_patients: int = 50,
    slides_per_patient_range: tuple[int, int] = (1, 3),
    prevalence: float = 0.7,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build synthetic labels + manifest DataFrames matching the pipeline schemas.

    Args:
        n_patients: number of patients to generate (may be 0).
        slides_per_patient_range: (min, max) inclusive range of slides per patient.
        prevalence: target GEC+ prevalence (per-patient Bernoulli).
        seed: RNG seed for reproducibility.

    Returns:
        labels_df: one row per patient. Columns match labels.parquet contract:
            patient_id (str), ERFE_on/HOXC6_on/LAMP5_on/ULBP2_on (bool),
            gec_score (int), gec_positive (bool), label_source (str).
        manifest_df: one row per slide. Columns match slide_manifest.parquet
            contract (required columns).

    Invariants preserved by construction:
        gec_score == sum(gene flags)
        gec_positive == (gec_score >= 1)
    """
    rng = np.random.default_rng(seed)

    stage_values = ["Stage I", "Stage II", "Stage III", "Stage IV"]
    stage_weights = [0.12, 0.36, 0.32, 0.20]  # rough TCGA-COAD proportions
    tss_pool = ["3L", "A6", "CA", "DM", "G4", "QG", "T9", "WS"]
    genes = ["ERFE", "HOXC6", "LAMP5", "ULBP2"]

    labels_rows: list[dict] = []
    manifest_rows: list[dict] = []

    lo, hi = slides_per_patient_range

    for i in range(n_patients):
        tss = tss_pool[i % len(tss_pool)]
        patient_id = f"TCGA-{tss}-{i:04d}"

        gec_pos = bool(rng.random() < prevalence)
        if gec_pos:
            n_on = int(rng.integers(1, 5))  # 1..4 genes ON
            on_idx = set(rng.permutation(4)[:n_on].tolist())
            flags = {g: (j in on_idx) for j, g in enumerate(genes)}
        else:
            flags = {g: False for g in genes}
        gec_score = int(sum(flags.values()))

        labels_rows.append({
            "patient_id": patient_id,
            "ERFE_on": bool(flags["ERFE"]),
            "HOXC6_on": bool(flags["HOXC6"]),
            "LAMP5_on": bool(flags["LAMP5"]),
            "ULBP2_on": bool(flags["ULBP2"]),
            "gec_score": gec_score,
            "gec_positive": gec_pos,
            "label_source": "synthetic",
        })

        stage = str(rng.choice(stage_values, p=stage_weights))
        n_slides = int(rng.integers(lo, hi + 1))
        for k in range(n_slides):
            slide_id = f"{patient_id}-01Z-00-DX{k+1}.synth"
            manifest_rows.append({
                "patient_id": patient_id,
                "slide_id": slide_id,
                "slide_path": f"/fake/{slide_id}.svs",
                "slide_type": "DX",
                "sample_type": "tumor",
                "tissue_source_site": tss,
                "stage_uicc": stage,
                "grade": np.nan,
                "mmr_status": np.nan,
                "kras_status": np.nan,
                "braf_status": np.nan,
            })

    # Explicit schemas even when empty, so downstream parquet writes succeed.
    labels_cols = [
        "patient_id", "ERFE_on", "HOXC6_on", "LAMP5_on", "ULBP2_on",
        "gec_score", "gec_positive", "label_source",
    ]
    manifest_cols = [
        "patient_id", "slide_id", "slide_path", "slide_type", "sample_type",
        "tissue_source_site", "stage_uicc",
        "grade", "mmr_status", "kras_status", "braf_status",
    ]
    labels_df = pd.DataFrame(labels_rows, columns=labels_cols)
    manifest_df = pd.DataFrame(manifest_rows, columns=manifest_cols)
    return labels_df, manifest_df


def _write_and_build_cfg(
    workdir: Path,
    labels_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 0,
    stratify_by: tuple[str, ...] = ("gec_status", "stage_uicc"),
):
    """Write DFs to parquet under workdir and return an OmegaConf matching the
    splitter's contract (paths.manifest / paths.labels / paths.splits,
    splits.n_folds, splits.stratify_by, project.seed)."""
    workdir.mkdir(parents=True, exist_ok=True)
    manifest_path = workdir / "manifest.parquet"
    labels_path = workdir / "labels.parquet"
    splits_path = workdir / "splits.parquet"
    manifest_df.to_parquet(manifest_path, index=False)
    labels_df.to_parquet(labels_path, index=False)
    return OmegaConf.create({
        "paths": {
            "manifest": str(manifest_path),
            "labels": str(labels_path),
            "splits": str(splits_path),
        },
        "splits": {"n_folds": n_folds, "stratify_by": list(stratify_by)},
        "project": {"seed": seed},
    })


# ---------- Tests ----------

N_FOLDS = 5


def test_no_patient_leakage_across_folds(tmp_path):
    """Per fold: intersection of train and val patient sets must be empty."""
    mod = _import_04_make_splits()
    labels, manifest = make_synthetic_labels_and_manifest(
        n_patients=50, slides_per_patient_range=(1, 3), prevalence=0.7, seed=42
    )
    cfg = _write_and_build_cfg(tmp_path, labels, manifest, n_folds=N_FOLDS, seed=42)
    splits, _, _ = mod.make_splits(cfg)

    for k in range(N_FOLDS):
        col = f"fold_{k}_split"
        train_ids = set(splits.loc[splits[col] == "train", "patient_id"])
        val_ids = set(splits.loc[splits[col] == "val", "patient_id"])
        leaked = train_ids & val_ids
        assert leaked == set(), (
            f"Fold {k}: {len(leaked)} patient(s) appear in both train and val: "
            f"{sorted(leaked)[:10]}"
        )


def test_every_patient_appears_in_val_exactly_once(tmp_path):
    """Across N folds, each patient must be in val exactly once."""
    mod = _import_04_make_splits()
    labels, manifest = make_synthetic_labels_and_manifest(
        n_patients=50, slides_per_patient_range=(1, 3), prevalence=0.7, seed=42
    )
    cfg = _write_and_build_cfg(tmp_path, labels, manifest, n_folds=N_FOLDS, seed=42)
    splits, _, _ = mod.make_splits(cfg)

    val_counts: Counter[str] = Counter()
    for k in range(N_FOLDS):
        col = f"fold_{k}_split"
        val_ids = splits.loc[splits[col] == "val", "patient_id"].tolist()
        val_counts.update(val_ids)

    all_patients = set(splits["patient_id"])
    expected = Counter({pid: 1 for pid in all_patients})
    wrong = {pid: c for pid, c in val_counts.items() if c != 1}
    assert val_counts == expected, (
        f"Patients with wrong val count (expected 1, got other): {wrong}"
    )


# Tested on seeds 0-9, all pass at ±8pp. If flaky, investigate splitter,
# do not relax tolerance.
# n_patients=300 is chosen to approach the real TCGA-COAD cohort size (~350
# diagnostic-slide patients). Composite strata (gec_status × stage_uicc ≈ 8
# cells) then have ~10-40 members each, making StratifiedGroupKFold's
# stratification guarantee achievable within ±8pp deterministically.
@pytest.mark.parametrize("seed", list(range(10)))
def test_stratification_preserves_prevalence(tmp_path, seed):
    """Per-fold absolute delta between train prevalence and val prevalence
    must stay within ±8 percentage points (aligned with the splitter's
    internal QC warn threshold)."""
    mod = _import_04_make_splits()
    labels, manifest = make_synthetic_labels_and_manifest(
        n_patients=300, slides_per_patient_range=(1, 3), prevalence=0.7, seed=seed
    )
    cfg = _write_and_build_cfg(tmp_path, labels, manifest, n_folds=N_FOLDS, seed=seed)
    splits, labels_used, _ = mod.make_splits(cfg)
    merged = splits.merge(
        labels_used[["patient_id", "gec_positive"]], on="patient_id"
    )

    for k in range(N_FOLDS):
        col = f"fold_{k}_split"
        prev_train = float(merged.loc[merged[col] == "train", "gec_positive"].mean())
        prev_val = float(merged.loc[merged[col] == "val", "gec_positive"].mean())
        delta = abs(prev_train - prev_val)
        assert delta <= 0.08, (
            f"seed={seed} fold={k}: |prev_train - prev_val| = {delta:.3f} > 0.08 "
            f"(train={prev_train:.3f}, val={prev_val:.3f})"
        )


def test_rare_strata_emit_user_warning(tmp_path):
    """A UserWarning matching rare-strata keywords must be emitted during
    make_splits when some composite strata have < n_splits members.

    Currently passes via sklearn's built-in warning. Will continue to pass
    after step 3 adds our own RareStratumWarning. Documents that users
    receive a visible signal; does not enforce our own code path specifically.
    """
    mod = _import_04_make_splits()
    # At n_patients=50 with 8 composite strata (gec_status × stage_uicc) and
    # the stage_weights used by make_synthetic_labels_and_manifest, at least
    # one stratum will have < n_splits=5 members with near certainty.
    labels, manifest = make_synthetic_labels_and_manifest(
        n_patients=50, slides_per_patient_range=(1, 2), prevalence=0.7, seed=0
    )
    cfg = _write_and_build_cfg(tmp_path, labels, manifest, n_folds=N_FOLDS, seed=0)
    # Soft match on keywords likely stable across sklearn versions and any
    # wording our own wrapper might adopt: "least populated", "fewer members",
    # a mention of "n_splits", or the word "stratum" in our own message.
    with pytest.warns(
        UserWarning,
        match=r"(?i)(least populated|fewer members|n_splits|stratum)",
    ):
        mod.make_splits(cfg)


def test_rare_strata_are_logged_in_qc_output(tmp_path):
    """EXPECTED RED until step 3.

    Methodologically important: a warning on stderr gets lost in run logs,
    but a structured audit entry in splits.qc.json is inspectable post-hoc
    by a manuscript reviewer. This test enforces that contract.

    The rare_strata entry must be:
      - a list (possibly empty).
      - when present, each element has exactly the keys
        {stratum, count, n_splits_threshold, expected_per_fold}.
      - values have the expected types and satisfy the invariants
        count < n_splits_threshold and
        expected_per_fold == round(count / n_splits_threshold, 2).
    The .qc.json is written to disk (mirroring main()) and re-loaded, so
    the test also covers JSON round-trip (e.g. numpy int64 serialization).
    """
    mod = _import_04_make_splits()
    # Same rare-strata-inducing fixture as the warning test.
    labels, manifest = make_synthetic_labels_and_manifest(
        n_patients=50, slides_per_patient_range=(1, 2), prevalence=0.7, seed=0
    )
    cfg = _write_and_build_cfg(tmp_path, labels, manifest, n_folds=N_FOLDS, seed=0)

    splits, labels_used, strata = mod.make_splits(cfg)
    metrics = mod.run_qc(splits, labels_used, strata, cfg)

    # Mirror main(): write splits.qc.json next to splits.parquet.
    splits_path = Path(cfg.paths.splits)
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(splits_path, index=False)
    qc_path = splits_path.with_suffix(".qc.json")
    qc_path.write_text(json.dumps(metrics, indent=2, default=str))

    # Re-read from disk — catches serialization bugs (e.g. numpy int64).
    reloaded = json.loads(qc_path.read_text())

    assert "rare_strata" in reloaded, (
        "splits.qc.json is missing the 'rare_strata' audit key"
    )
    entries = reloaded["rare_strata"]
    assert isinstance(entries, list), (
        f"'rare_strata' must be a list, got {type(entries).__name__}"
    )
    assert len(entries) > 0, (
        "Synthetic fixture (n=50, composite strata) should produce at least "
        "one rare stratum"
    )

    expected_keys = {"stratum", "count", "n_splits_threshold", "expected_per_fold"}
    for entry in entries:
        assert set(entry.keys()) == expected_keys, (
            f"rare_strata entry has keys {set(entry.keys())}, "
            f"expected exactly {expected_keys}"
        )
        assert isinstance(entry["stratum"], str)
        assert isinstance(entry["count"], int)
        assert isinstance(entry["n_splits_threshold"], int)
        assert isinstance(entry["expected_per_fold"], float)
        assert entry["count"] < entry["n_splits_threshold"], (
            f"entry {entry!r} violates rarity invariant"
        )
        assert entry["expected_per_fold"] == round(
            entry["count"] / entry["n_splits_threshold"], 2
        ), (
            f"entry {entry!r} has inconsistent expected_per_fold"
        )


def test_multi_slide_patient_kept_together_in_same_split(tmp_path):
    """When a patient has multiple slides in the manifest, joining splits with
    the manifest must yield the same split assignment for all its slides.

    This invariant protects the methodological guarantee in the event the
    one-slide-per-patient rule is later relaxed to increase N."""
    mod = _import_04_make_splits()
    # Force every patient to have 2-3 slides.
    labels, manifest = make_synthetic_labels_and_manifest(
        n_patients=30, slides_per_patient_range=(2, 3), prevalence=0.7, seed=1
    )
    slide_counts = manifest.groupby("patient_id").size()
    assert (slide_counts >= 2).all(), "Fixture should force multi-slide patients"

    cfg = _write_and_build_cfg(tmp_path, labels, manifest, n_folds=N_FOLDS, seed=1)
    splits, _, _ = mod.make_splits(cfg)

    joined = manifest.merge(splits, on="patient_id")
    for k in range(N_FOLDS):
        col = f"fold_{k}_split"
        per_patient_unique = joined.groupby("patient_id")[col].nunique()
        offenders = per_patient_unique[per_patient_unique > 1].index.tolist()
        assert not offenders, (
            f"Fold {k}: {len(offenders)} patient(s) have slides in different "
            f"splits: {offenders[:10]}"
        )


def test_empty_dataset_raises(tmp_path):
    """make_splits must raise — not produce empty folds — when there are no
    labeled patients at all, or fewer patients than requested folds."""
    mod = _import_04_make_splits()

    # Case A: zero patients.
    labels_empty, manifest_empty = make_synthetic_labels_and_manifest(
        n_patients=0, seed=0
    )
    cfg_empty = _write_and_build_cfg(
        tmp_path / "case_empty", labels_empty, manifest_empty,
        n_folds=N_FOLDS, seed=0,
    )
    with pytest.raises(Exception):
        mod.make_splits(cfg_empty)

    # Case B: fewer patients than requested folds.
    labels_small, manifest_small = make_synthetic_labels_and_manifest(
        n_patients=N_FOLDS - 1, seed=0
    )
    cfg_small = _write_and_build_cfg(
        tmp_path / "case_small", labels_small, manifest_small,
        n_folds=N_FOLDS, seed=0,
    )
    with pytest.raises(Exception):
        mod.make_splits(cfg_small)

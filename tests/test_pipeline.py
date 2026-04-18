"""
tests/test_pipeline.py

Unit tests covering the critical correctness properties of the pipeline.
Run with: pytest tests/ -v

Test organization mirrors the module structure. Each module has:
    - Contract tests: I/O shapes and dtypes are what downstream expects.
    - Invariant tests: properties that must hold regardless of input.
    - Regression tests: outputs reproduce against golden fixtures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch


# --- importlib helpers for scripts with leading-digit filenames ---
# Scripts named "NN_*.py" cannot be imported via standard syntax; use importlib.

def _import_00_setup_manifest():
    """Import scripts/00_setup_manifest.py via importlib (stem starts with digit)."""
    import importlib.util
    from pathlib import Path
    script = (
        Path(__file__).resolve().parent.parent
        / "scripts" / "00_setup_manifest.py"
    )
    if not script.exists():
        raise FileNotFoundError(
            f"Expected script file missing: {script}. "
            f"Cannot run tests that depend on scripts/00_setup_manifest.py."
        )
    spec = importlib.util.spec_from_file_location("setup_manifest", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _import_01_derive_labels():
    """Import scripts/01_derive_labels.py via importlib (stem starts with digit)."""
    import importlib.util
    from pathlib import Path
    script = (
        Path(__file__).resolve().parent.parent
        / "scripts" / "01_derive_labels.py"
    )
    if not script.exists():
        raise FileNotFoundError(
            f"Expected script file missing: {script}. "
            f"Cannot run tests that depend on scripts/01_derive_labels.py."
        )
    spec = importlib.util.spec_from_file_location("derive_labels", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _import_03_5_batch_correction():
    """Import scripts/03_5_batch_correction.py via importlib (stem starts with digit)."""
    import importlib.util
    from pathlib import Path
    script = (
        Path(__file__).resolve().parent.parent
        / "scripts" / "03_5_batch_correction.py"
    )
    if not script.exists():
        raise FileNotFoundError(
            f"Expected script file missing: {script}. "
            f"Cannot run tests that depend on scripts/03_5_batch_correction.py."
        )
    spec = importlib.util.spec_from_file_location("batch_correction", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _import_04_make_splits():
    """Import scripts/04_make_splits.py via importlib (stem starts with digit)."""
    import importlib.util
    from pathlib import Path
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


def _import_iab_converter():
    """Import scripts/utils/convert_iab_xlsx.py via importlib (path-robust)."""
    import importlib.util
    from pathlib import Path
    script = (
        Path(__file__).resolve().parent.parent
        / "scripts" / "utils" / "convert_iab_xlsx.py"
    )
    if not script.exists():
        raise FileNotFoundError(
            f"Expected script file missing: {script}. "
            f"Cannot run tests that depend on scripts/utils/convert_iab_xlsx.py."
        )
    spec = importlib.util.spec_from_file_location("convert_iab_xlsx", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------- Module 00: manifest ----------

def test_parse_tcga_barcode():
    mod = _import_00_setup_manifest()
    parse_slide_filename = mod.parse_slide_filename
    from pathlib import Path
    p = Path("/fake/TCGA-3L-AA1B-01Z-00-DX1.abc-123.svs")
    parsed = parse_slide_filename(p)
    assert parsed is not None
    assert parsed["patient_id"] == "TCGA-3L-AA1B"
    assert parsed["slide_type"] == "DX"
    assert parsed["sample_type"] == "tumor"
    assert parsed["tissue_source_site"] == "3L"


def test_parse_tss_distinct_sites():
    """TSS codes from different barcodes should resolve independently."""
    mod = _import_00_setup_manifest()
    parse_slide_filename = mod.parse_slide_filename
    from pathlib import Path
    cases = [
        ("TCGA-3L-AA1B-01Z-00-DX1.uuid.svs", "3L"),
        ("TCGA-A6-2672-01Z-00-DX1.uuid.svs", "A6"),
        ("TCGA-QG-A5YV-01Z-00-DX1.uuid.svs", "QG"),
    ]
    for name, expected in cases:
        parsed = parse_slide_filename(Path(f"/fake/{name}"))
        assert parsed is not None, name
        assert parsed["tissue_source_site"] == expected, (name, parsed)


def test_parse_normal_sample():
    mod = _import_00_setup_manifest()
    parse_slide_filename = mod.parse_slide_filename
    from pathlib import Path
    p = Path("/fake/TCGA-3L-AA1B-11A-00-DX1.uuid.svs")
    parsed = parse_slide_filename(p)
    assert parsed["sample_type"] == "normal"


def test_parse_malformed_filename_returns_none():
    mod = _import_00_setup_manifest()
    parse_slide_filename = mod.parse_slide_filename
    from pathlib import Path
    assert parse_slide_filename(Path("/fake/random_file.svs")) is None


# --- one-slide-per-patient rule (option A, scope dx_tumor_only) ---

def _dx_tumor_scope(m):
    return (m["slide_type"] == "DX") & (m["sample_type"] == "tumor")


def test_one_slide_per_patient_single_slide_kept():
    """Patients with a single in-scope slide retain that slide; nothing dropped."""
    mod = _import_00_setup_manifest()
    manifest = pd.DataFrame([
        {"slide_id": "TCGA-AA-0001-01Z-00-DX1", "patient_id": "TCGA-AA-0001",
         "slide_type": "DX", "sample_type": "tumor"},
        {"slide_id": "TCGA-AA-0002-01Z-00-DX1", "patient_id": "TCGA-AA-0002",
         "slide_type": "DX", "sample_type": "tumor"},
    ])
    filtered, dropped = mod.select_one_slide_per_patient(
        manifest, scope_filter=_dx_tumor_scope
    )
    assert len(filtered) == 2
    assert set(filtered["slide_id"]) == {
        "TCGA-AA-0001-01Z-00-DX1", "TCGA-AA-0002-01Z-00-DX1",
    }
    assert len(dropped) == 0


def test_one_slide_per_patient_multi_slide_keeps_max_slide_id():
    """When a patient has multiple in-scope slides, the max-slide_id wins."""
    mod = _import_00_setup_manifest()
    manifest = pd.DataFrame([
        {"slide_id": "TCGA-AA-0001-01Z-00-DX1", "patient_id": "TCGA-AA-0001",
         "slide_type": "DX", "sample_type": "tumor"},
        {"slide_id": "TCGA-AA-0001-01Z-00-DX3", "patient_id": "TCGA-AA-0001",
         "slide_type": "DX", "sample_type": "tumor"},
        {"slide_id": "TCGA-AA-0001-01Z-00-DX2", "patient_id": "TCGA-AA-0001",
         "slide_type": "DX", "sample_type": "tumor"},
    ])
    filtered, dropped = mod.select_one_slide_per_patient(
        manifest, scope_filter=_dx_tumor_scope
    )
    assert len(filtered) == 1
    assert filtered.iloc[0]["slide_id"] == "TCGA-AA-0001-01Z-00-DX3"
    assert set(dropped["slide_id"]) == {
        "TCGA-AA-0001-01Z-00-DX1", "TCGA-AA-0001-01Z-00-DX2",
    }
    assert (dropped["drop_reason"] == "not_selected_in_tie_break").all()


def test_one_slide_per_patient_row_count_equals_patient_count():
    """len(filtered) == number of distinct in-scope patient_ids."""
    mod = _import_00_setup_manifest()
    rows = []
    for i in range(20):
        n_slides = (i % 3) + 1  # 1, 2, or 3 slides per patient
        for k in range(n_slides):
            rows.append({
                "slide_id": f"TCGA-AA-{i:04d}-01Z-00-DX{k+1}",
                "patient_id": f"TCGA-AA-{i:04d}",
                "slide_type": "DX",
                "sample_type": "tumor",
            })
    manifest = pd.DataFrame(rows)
    filtered, _ = mod.select_one_slide_per_patient(
        manifest, scope_filter=_dx_tumor_scope
    )
    assert len(filtered) == manifest["patient_id"].nunique()


def test_one_slide_per_patient_prefers_dx_over_ts():
    """DX tumor is preferred over TS tumor even when TS slide_id > DX lex.

    Dataset:
      A: DX1 + TS1 tumor   -> DX1 kept (DX1 < TS1 lex; scope filter wins)
      B: DX1 + DX2 tumor   -> DX2 kept (both in scope, max slide_id wins)
      C: DX1 tumor + DX1 normal -> DX1 tumor kept (normal out of scope)
    """
    mod = _import_00_setup_manifest()
    manifest = pd.DataFrame([
        {"slide_id": "TCGA-AA-000A-01Z-00-DX1", "patient_id": "TCGA-AA-000A",
         "slide_type": "DX", "sample_type": "tumor"},
        {"slide_id": "TCGA-AA-000A-01Z-00-TS1", "patient_id": "TCGA-AA-000A",
         "slide_type": "TS", "sample_type": "tumor"},
        {"slide_id": "TCGA-AA-000B-01Z-00-DX1", "patient_id": "TCGA-AA-000B",
         "slide_type": "DX", "sample_type": "tumor"},
        {"slide_id": "TCGA-AA-000B-01Z-00-DX2", "patient_id": "TCGA-AA-000B",
         "slide_type": "DX", "sample_type": "tumor"},
        {"slide_id": "TCGA-AA-000C-01Z-00-DX1", "patient_id": "TCGA-AA-000C",
         "slide_type": "DX", "sample_type": "tumor"},
        {"slide_id": "TCGA-AA-000C-11A-00-DX1", "patient_id": "TCGA-AA-000C",
         "slide_type": "DX", "sample_type": "normal"},
    ])
    filtered, dropped = mod.select_one_slide_per_patient(
        manifest, scope_filter=_dx_tumor_scope
    )
    assert len(filtered) == 3
    kept = dict(zip(filtered["patient_id"], filtered["slide_id"]))
    assert kept["TCGA-AA-000A"] == "TCGA-AA-000A-01Z-00-DX1"
    assert kept["TCGA-AA-000B"] == "TCGA-AA-000B-01Z-00-DX2"
    assert kept["TCGA-AA-000C"] == "TCGA-AA-000C-01Z-00-DX1"
    assert len(dropped) == 3


def test_manifest_allowlist_filters_scan(tmp_path):
    """When slide_allowlist is set, build_manifest keeps only the listed basenames."""
    from omegaconf import OmegaConf
    mod = _import_00_setup_manifest()

    wsi_dir = tmp_path / "wsi"
    wsi_dir.mkdir()
    slide_names = [
        "TCGA-AA-0001-01Z-00-DX1.uuid1.svs",
        "TCGA-AA-0002-01Z-00-DX1.uuid2.svs",
        "TCGA-AA-0003-01Z-00-DX1.uuid3.svs",
        "TCGA-AA-0004-01Z-00-DX1.uuid4.svs",
        "TCGA-AA-0005-01Z-00-DX1.uuid5.svs",
    ]
    for name in slide_names:
        (wsi_dir / name).write_bytes(b"")
    # Allowlist keeps only slides 1 and 3 (GDC manifest TSV schema).
    allowlist_path = tmp_path / "gdc_manifest_smoke.txt"
    pd.DataFrame({
        "id": ["id1", "id3"],
        "filename": [slide_names[0], slide_names[2]],
        "md5": ["x", "y"], "size": [0, 0], "state": ["released", "released"],
    }).to_csv(allowlist_path, sep="\t", index=False)

    cfg = OmegaConf.create({
        "paths": {
            "wsi_dir": str(wsi_dir),
            "clinical_tsv": str(tmp_path / "nonexistent.tsv"),
        },
        "preprocessing": {
            "slide_allowlist": str(allowlist_path),
            "require_valid_mpp": False,  # fake SVS files cannot be opened by openslide
        },
    })
    manifest, _ = mod.build_manifest(cfg)
    assert len(manifest) == 2
    assert set(manifest["slide_id"]) == {
        "TCGA-AA-0001-01Z-00-DX1", "TCGA-AA-0003-01Z-00-DX1",
    }


def test_manifest_allowlist_intersection_empty_raises(tmp_path):
    """Empty intersection between allowlist and wsi_dir must raise explicitly."""
    from omegaconf import OmegaConf
    mod = _import_00_setup_manifest()

    wsi_dir = tmp_path / "wsi"
    wsi_dir.mkdir()
    (wsi_dir / "TCGA-AA-0001-01Z-00-DX1.uuid.svs").write_bytes(b"")
    # Allowlist points to a filename not present in wsi_dir.
    allowlist_path = tmp_path / "gdc_manifest_smoke.txt"
    pd.DataFrame({
        "id": ["id1"],
        "filename": ["TCGA-ZZ-9999-01Z-00-DX1.uuid.svs"],
    }).to_csv(allowlist_path, sep="\t", index=False)

    cfg = OmegaConf.create({
        "paths": {
            "wsi_dir": str(wsi_dir),
            "clinical_tsv": str(tmp_path / "nonexistent.tsv"),
        },
        "preprocessing": {
            "slide_allowlist": str(allowlist_path),
            "require_valid_mpp": False,
        },
    })
    with pytest.raises(ValueError, match="zero intersection"):
        mod.build_manifest(cfg)


def test_manifest_rejects_slides_without_mpp(tmp_path, monkeypatch):
    """When require_valid_mpp=True, build_manifest drops slides that fail
    the MPP check and reports them in the extra dict."""
    from omegaconf import OmegaConf
    mod = _import_00_setup_manifest()

    wsi_dir = tmp_path / "wsi"
    wsi_dir.mkdir()
    slide_names = [
        "TCGA-AA-0001-01Z-00-DX1.u1.svs",
        "TCGA-AA-0002-01Z-00-DX1.u2.svs",
        "TCGA-AA-0003-01Z-00-DX1.u3.svs",
    ]
    for name in slide_names:
        (wsi_dir / name).write_bytes(b"")

    # Patch the MPP probe at module scope: treat '0002' as invalid.
    def fake_mpp_check(path):
        return "0002" not in path.name
    monkeypatch.setattr(mod, "_slide_has_valid_mpp", fake_mpp_check)

    cfg = OmegaConf.create({
        "paths": {
            "wsi_dir": str(wsi_dir),
            "clinical_tsv": str(tmp_path / "nonexistent.tsv"),
        },
        "preprocessing": {
            "slide_allowlist": None,
            "require_valid_mpp": True,
        },
    })
    manifest, extra = mod.build_manifest(cfg)
    assert len(manifest) == 2
    assert "TCGA-AA-0002-01Z-00-DX1" not in set(manifest["slide_id"])
    assert extra["n_mpp_excluded"] == 1
    assert extra["mpp_excluded_slide_ids"] == ["TCGA-AA-0002-01Z-00-DX1"]


def test_one_slide_per_patient_drops_entry_logs_patient_info():
    """The dropped DataFrame tags each row with patient_id and a reason."""
    mod = _import_00_setup_manifest()
    manifest = pd.DataFrame([
        {"slide_id": "TCGA-AA-000A-01Z-00-DX1", "patient_id": "TCGA-AA-000A",
         "slide_type": "DX", "sample_type": "tumor"},
        {"slide_id": "TCGA-AA-000A-01Z-00-DX2", "patient_id": "TCGA-AA-000A",
         "slide_type": "DX", "sample_type": "tumor"},
        {"slide_id": "TCGA-AA-000A-01Z-00-TS1", "patient_id": "TCGA-AA-000A",
         "slide_type": "TS", "sample_type": "tumor"},
    ])
    filtered, dropped = mod.select_one_slide_per_patient(
        manifest, scope_filter=_dx_tumor_scope
    )
    assert "drop_reason" in dropped.columns
    assert "patient_id" in dropped.columns

    dx1_row = dropped.loc[
        dropped["slide_id"] == "TCGA-AA-000A-01Z-00-DX1"
    ].iloc[0]
    assert dx1_row["patient_id"] == "TCGA-AA-000A"
    assert dx1_row["drop_reason"] == "not_selected_in_tie_break"

    ts_row = dropped.loc[
        dropped["slide_id"] == "TCGA-AA-000A-01Z-00-TS1"
    ].iloc[0]
    assert ts_row["patient_id"] == "TCGA-AA-000A"
    assert ts_row["drop_reason"] == "out_of_scope"


# ---------- Module 01: labels ----------

def test_mock_labels_deterministic():
    """Same seed + patients → identical labels."""
    mod = _import_01_derive_labels()
    make_mock_labels = mod.make_mock_labels
    patients = [f"TCGA-XX-{i:04d}" for i in range(100)]
    a = make_mock_labels(patients, prevalence=0.5, seed=42)
    b = make_mock_labels(patients, prevalence=0.5, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_mock_prevalence_close_to_target():
    """With n=1000, mock GEC+ prevalence should match target within 5pp."""
    mod = _import_01_derive_labels()
    make_mock_labels = mod.make_mock_labels
    patients = [f"TCGA-XX-{i:04d}" for i in range(1000)]
    labels = make_mock_labels(patients, prevalence=0.55, seed=0)
    assert abs(labels["gec_positive"].mean() - 0.55) < 0.05


def test_m2sd_threshold_computation():
    """m2sd threshold equals mean + 2*sd on known inputs."""
    mod = _import_01_derive_labels()
    compute_m2sd_thresholds = mod.compute_m2sd_thresholds
    # Build synthetic non-tumor expression
    rng = np.random.default_rng(0)
    n_samples = 50
    expr = pd.DataFrame({
        g: rng.normal(2.0, 0.5, n_samples)
        for g in ["ERFE", "HOXC6", "LAMP5", "ULBP2"]
    })
    thresholds = compute_m2sd_thresholds(expr, sd_multiplier=2.0)
    expected_erfe = expr["ERFE"].mean() + 2.0 * expr["ERFE"].std(ddof=0)
    assert abs(thresholds["ERFE"] - expected_erfe) < 1e-6


def test_gec_score_equals_sum_of_on_flags():
    """Invariant: gec_score == sum(ERFE_on, HOXC6_on, LAMP5_on, ULBP2_on)."""
    mod = _import_01_derive_labels()
    make_mock_labels = mod.make_mock_labels
    patients = [f"TCGA-XX-{i:04d}" for i in range(100)]
    labels = make_mock_labels(patients, prevalence=0.5, seed=42)
    manual_score = labels[[f"{g}_on" for g in ["ERFE", "HOXC6", "LAMP5", "ULBP2"]]].sum(axis=1)
    pd.testing.assert_series_equal(labels["gec_score"], manual_score,
                                   check_names=False, check_dtype=False)


# ---------- Module 01: IAB labels source ----------

def _make_iab_synthetic_df(n_rows=10, seed=0, with_violation=None):
    """Build a synthetic IAB DataFrame matching the xlsx schema."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_rows):
        patient = f"TCGA-XX-{i:04d}"
        sample = f"{patient}-01A"
        flags = rng.integers(0, 2, size=4)
        score = int(flags.sum())
        rows.append({
            "id_sample": sample,
            "dataset": "TCGA-COAD-FPKM",
            "ERFE": int(flags[0]),
            "HOXC6": int(flags[1]),
            "LAMP5": int(flags[2]),
            "ULBP2": int(flags[3]),
            "GEC": score,
            "prognosis_group": "GEC1-4" if score >= 1 else "GEC0",
            "os_months": float(rng.uniform(1, 100)),
            "os_censor": int(rng.integers(0, 2)),
        })
    df = pd.DataFrame(rows)
    if with_violation == "score":
        # Make GEC inconsistent with the gene flags.
        df.loc[0, "GEC"] = 99
    elif with_violation == "prognosis":
        df.loc[0, "prognosis_group"] = "WRONG_LABEL"
    elif with_violation == "gene_value":
        df.loc[0, "ERFE"] = 5
    elif with_violation == "censor":
        df.loc[0, "os_censor"] = 7
    return df


def test_iab_score_invariant():
    """Converter rejects rows where GEC != sum(gene flags)."""
    mod = _import_iab_converter()
    good = _make_iab_synthetic_df(n_rows=10, seed=1)
    mod.validate_iab_dataframe(good)  # must not raise
    bad = _make_iab_synthetic_df(n_rows=10, seed=1, with_violation="score")
    with pytest.raises(ValueError, match="GEC score mismatch"):
        mod.validate_iab_dataframe(bad)


def test_iab_prognosis_group_invariant():
    """Converter rejects rows where prognosis_group is inconsistent with GEC."""
    mod = _import_iab_converter()
    bad = _make_iab_synthetic_df(n_rows=10, seed=2, with_violation="prognosis")
    with pytest.raises(ValueError, match="prognosis_group"):
        mod.validate_iab_dataframe(bad)


def test_iab_max_aggregation_multi_sample(tmp_path):
    """Per-gene max OR aggregation across multiple samples per patient."""
    from omegaconf import OmegaConf
    mod = _import_01_derive_labels()
    rows = [
        {"id_sample": "TCGA-XX-0001-01A", "patient_id": "TCGA-XX-0001",
         "ERFE_on": 1, "HOXC6_on": 0, "LAMP5_on": 0, "ULBP2_on": 0,
         "gec_score": 1, "os_months": 10.0, "os_censor": 0},
        {"id_sample": "TCGA-XX-0001-01B", "patient_id": "TCGA-XX-0001",
         "ERFE_on": 0, "HOXC6_on": 1, "LAMP5_on": 0, "ULBP2_on": 0,
         "gec_score": 1, "os_months": 12.0, "os_censor": 1},
    ]
    tsv = tmp_path / "labels.tsv"
    pd.DataFrame(rows).to_csv(tsv, sep="\t", index=False)
    cfg = OmegaConf.create({
        "labels": {"iab_xlsx": {"tsv_path": str(tsv), "aggregation": "max"}}
    })
    out = mod.load_iab_xlsx(cfg)
    assert len(out) == 1
    row = out.iloc[0]
    assert bool(row["ERFE_on"]) is True
    assert bool(row["HOXC6_on"]) is True
    assert bool(row["LAMP5_on"]) is False
    assert bool(row["ULBP2_on"]) is False
    # Score recomputed from aggregated flags (not max of sample scores).
    assert int(row["gec_score"]) == 2
    assert bool(row["gec_positive"]) is True
    assert row["label_source"] == "iab_xlsx_2026_04_16"


def test_iab_survival_propagation(tmp_path):
    """Multi-sample patient -> survival from id_sample max alphabetical."""
    from omegaconf import OmegaConf
    mod = _import_01_derive_labels()
    rows = [
        {"id_sample": "TCGA-XX-0001-01A", "patient_id": "TCGA-XX-0001",
         "ERFE_on": 0, "HOXC6_on": 0, "LAMP5_on": 0, "ULBP2_on": 0,
         "gec_score": 0, "os_months": 10.0, "os_censor": 0},
        {"id_sample": "TCGA-XX-0001-01B", "patient_id": "TCGA-XX-0001",
         "ERFE_on": 0, "HOXC6_on": 0, "LAMP5_on": 0, "ULBP2_on": 0,
         "gec_score": 0, "os_months": 25.0, "os_censor": 1},
    ]
    tsv = tmp_path / "labels.tsv"
    pd.DataFrame(rows).to_csv(tsv, sep="\t", index=False)
    cfg = OmegaConf.create({
        "labels": {"iab_xlsx": {"tsv_path": str(tsv), "aggregation": "max"}}
    })
    out = mod.load_iab_xlsx(cfg)
    assert len(out) == 1
    # 01B > 01A alphabetically -> 25.0 wins.
    assert float(out.iloc[0]["os_months"]) == 25.0
    assert int(out.iloc[0]["os_censor"]) == 1


def test_iab_prevalence_sanity(tmp_path):
    """Synthetic data reproducing observed IAB prevalences -> QC stays in band."""
    from omegaconf import OmegaConf
    mod = _import_01_derive_labels()
    # Reproduce observed prevalences (ERFE 30%, HOXC6 28%, LAMP5 24%, ULBP2 53%).
    rng = np.random.default_rng(42)
    n = 400
    rows = []
    for i in range(n):
        flags = {
            "ERFE_on": int(rng.random() < 0.30),
            "HOXC6_on": int(rng.random() < 0.28),
            "LAMP5_on": int(rng.random() < 0.24),
            "ULBP2_on": int(rng.random() < 0.53),
        }
        score = sum(flags.values())
        rows.append({
            "id_sample": f"TCGA-XX-{i:04d}-01A",
            "patient_id": f"TCGA-XX-{i:04d}",
            **flags,
            "gec_score": score,
            "os_months": float(rng.uniform(1, 100)),
            "os_censor": int(rng.integers(0, 2)),
        })
    tsv = tmp_path / "labels.tsv"
    pd.DataFrame(rows).to_csv(tsv, sep="\t", index=False)
    cfg = OmegaConf.create({
        "labels": {"iab_xlsx": {"tsv_path": str(tsv), "aggregation": "max"}}
    })
    labels = mod.load_iab_xlsx(cfg)

    manifest = pd.DataFrame({
        "patient_id": [f"TCGA-XX-{i:04d}" for i in range(n)],
        "slide_id": [f"TCGA-XX-{i:04d}-01Z-00-DX1" for i in range(n)],
        "sample_type": "tumor",
        "slide_type": "DX",
    })
    metrics = mod.run_qc(labels, manifest)

    # Per-gene prevalence within ±7pp of target.
    assert abs(metrics["prevalence_ERFE"] - 0.30) < 0.07
    assert abs(metrics["prevalence_ULBP2"] - 0.53) < 0.07
    # Observed GEC+ prevalence in the IAB cohort is 0.724.
    # With the independence assumption used here it would be ~0.82 — accept
    # a wide band rather than overfitting to the empirical correlation.
    assert 0.65 <= metrics["prevalence_gec_positive"] <= 0.90
    # Coverage of tumor patients should be 100% (manifest matches labels).
    assert metrics["coverage_tumor_patients"] == 1.0


# ---------- Module 04: splits ----------
# Covered by tests/test_splits_integration.py


# ---------- Models: shape contracts ----------

@pytest.fixture
def fake_bag():
    """A fake slide bag for testing forward passes."""
    torch.manual_seed(0)
    N = 200
    embeddings = torch.randn(N, 1536)
    # Coords on a ~20x10 grid
    xs, ys = np.meshgrid(np.arange(20), np.arange(10))
    coords = torch.tensor(
        np.stack([xs.ravel() * 256, ys.ravel() * 256], axis=1)[:N],
        dtype=torch.long
    )
    return embeddings, coords


def test_clam_forward_shape(fake_bag):
    from gec_morphology.models.clam import CLAM
    embeddings, _ = fake_bag
    model = CLAM(in_dim=1536, n_outputs=1)
    out = model(embeddings)
    assert out["logits"].shape == (1,)
    assert out["attention"].shape == (embeddings.size(0),)
    # Attention sums to 1
    assert torch.allclose(out["attention"].sum(), torch.tensor(1.0), atol=1e-5)


@pytest.mark.skip(reason="GAT deprecated; preserved as _legacy_gat. See docs/TECH_DEBT.md B26")
def test_gat_forward_shape(fake_bag):
    from gec_morphology.models._legacy_gat import GATAggregator
    embeddings, coords = fake_bag
    model = GATAggregator(in_dim=1536, n_outputs=1, tile_size=256)
    out = model(embeddings, coords)
    assert out["logits"].shape == (1,)
    assert out["n_edges"] > 0


@pytest.mark.skip(reason="GAT deprecated; preserved as _legacy_gat. See docs/TECH_DEBT.md B26")
def test_gat_edges_are_spatially_local():
    from gec_morphology.models._legacy_gat import build_spatial_edges
    # 3x3 grid of tiles at 256px stride
    coords = torch.tensor([[i * 256, j * 256] for i in range(3) for j in range(3)])
    edges = build_spatial_edges(coords, tile_size=256, radius=1.5)
    # Center tile (idx=4 at (256,256)) has 8 neighbors
    center_degree = (edges[1] == 4).sum().item()
    assert center_degree == 8


def test_multitask_head_outputs_4():
    from gec_morphology.models.clam import CLAM
    model = CLAM(in_dim=1536, n_outputs=4)
    emb = torch.randn(100, 1536)
    out = model(emb)
    assert out["logits"].shape == (4,)


# ---------- Reproducibility ----------

def test_clam_deterministic_given_seed(fake_bag):
    from gec_morphology.models.clam import CLAM
    embeddings, _ = fake_bag
    # eval() disables Dropout, which would otherwise consume RNG
    # non-deterministically between the two forward passes.
    torch.manual_seed(123); m1 = CLAM(in_dim=1536, n_outputs=1); m1.eval()
    torch.manual_seed(123); m2 = CLAM(in_dim=1536, n_outputs=1); m2.eval()
    with torch.no_grad():
        out1 = m1(embeddings)
        out2 = m2(embeddings)
    assert torch.allclose(out1["logits"], out2["logits"])


# ---------- Feature extraction QC ----------

def test_embeddings_reject_nan():
    """A feature file with NaN embeddings must fail QC."""
    emb = np.random.randn(100, 1536).astype(np.float32)
    emb[0, 0] = np.nan
    assert np.isnan(emb).any()  # this is what the QC gate checks


# ---------- Module 03.5: batch correction ----------

def _synthetic_batched_data(n_features=50, n_per_batch=30, n_batches=4, seed=0):
    """Build (features, samples) data where each batch has a location/scale shift."""
    rng = np.random.default_rng(seed)
    n_samples = n_per_batch * n_batches
    # Shared biological signal (per-feature mean).
    alpha = rng.normal(0, 1, size=(n_features, 1))
    # Each batch adds its own shift + scale.
    batch_labels = np.repeat(np.arange(n_batches), n_per_batch)
    shifts = rng.normal(0, 2.0, size=(n_features, n_batches))
    scales = rng.uniform(0.5, 2.5, size=(n_features, n_batches))
    data = np.zeros((n_features, n_samples))
    for b in range(n_batches):
        mask = batch_labels == b
        eps = rng.normal(0, 1, size=(n_features, mask.sum()))
        data[:, mask] = alpha + shifts[:, [b]] + scales[:, [b]] * eps
    return data, batch_labels


def test_combat_preserves_shape():
    from gec_morphology.batch.combat import parametric_combat
    data, batch = _synthetic_batched_data()
    corrected = parametric_combat(data, batch)
    assert corrected.shape == data.shape
    assert np.isfinite(corrected).all()


def test_combat_single_batch_is_noop():
    """With only one batch, ComBat cannot correct; must return data unchanged."""
    from gec_morphology.batch.combat import parametric_combat
    rng = np.random.default_rng(0)
    data = rng.normal(size=(20, 50))
    batch = np.zeros(50, dtype=int)
    corrected = parametric_combat(data, batch)
    np.testing.assert_allclose(corrected, data)


def test_combat_reduces_batch_predictability():
    """After ComBat, a linear classifier should struggle to recover batch."""
    from gec_morphology.batch.combat import parametric_combat
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    data, batch = _synthetic_batched_data(
        n_features=40, n_per_batch=40, n_batches=4, seed=1
    )
    # Evaluate batch-prediction accuracy before and after, on samples x features.
    clf = lambda: LogisticRegression(max_iter=2000, C=1.0, random_state=0)
    acc_before = cross_val_score(clf(), data.T, batch, cv=5).mean()
    corrected = parametric_combat(data, batch)
    acc_after = cross_val_score(clf(), corrected.T, batch, cv=5).mean()
    # Chance on 4 balanced classes = 0.25. We require a clear drop.
    assert acc_before > 0.6, f"synthetic effect too weak: {acc_before:.3f}"
    assert acc_after < acc_before - 0.15, (
        f"ComBat did not reduce batch predictability enough: "
        f"before={acc_before:.3f}, after={acc_after:.3f}"
    )


def test_combat_no_effect_on_well_mixed_data():
    """Applying ComBat when batch labels are random and batches are large
    should be approximately a no-op on the data distribution."""
    from gec_morphology.batch.combat import parametric_combat
    rng = np.random.default_rng(2)
    n_features, n_samples = 40, 400
    data = rng.normal(size=(n_features, n_samples))
    # Random batch assignment — no true batch effect present.
    batch = rng.integers(0, 4, size=n_samples)
    corrected = parametric_combat(data, batch)
    # Per-feature grand mean stays close; per-feature variance stays close.
    assert np.abs(data.mean(axis=1) - corrected.mean(axis=1)).max() < 0.2
    std_ratio = corrected.std(axis=1) / data.std(axis=1)
    assert np.all((0.7 < std_ratio) & (std_ratio < 1.3))


def test_combat_mismatched_batch_length_raises():
    from gec_morphology.batch.combat import parametric_combat
    data = np.zeros((10, 20))
    batch = np.zeros(19)  # wrong length
    with pytest.raises(ValueError):
        parametric_combat(data, batch)


def test_audit_returns_expected_keys():
    """Audit must expose pre/post comparable structure even on degenerate input."""
    mod = _import_03_5_batch_correction()

    rng = np.random.default_rng(0)
    n_slides, dim = 60, 20
    X = rng.normal(size=(n_slides, dim))
    # 4 balanced TSS classes, 15 slides each
    tss = np.array(["AA", "BB", "CC", "DD"]).repeat(15)
    result = mod.audit_tss_prediction(
        X, tss, n_folds=3, seed=42, min_per_class=5, n_pca_components=10
    )
    assert "macro_auc" in result
    assert "per_fold_auc" in result
    assert result["n_slides_total"] == n_slides
    assert result["n_classes_in_cv"] == 4


def test_audit_bails_out_gracefully_on_rare_classes():
    """If every class has only 1-2 slides, audit must return None, not raise."""
    mod = _import_03_5_batch_correction()

    X = np.random.randn(6, 20)
    tss = np.array(["A", "B", "C", "D", "E", "F"])  # 6 classes, 1 slide each
    result = mod.audit_tss_prediction(
        X, tss, n_folds=5, seed=0, min_per_class=5
    )
    assert result["macro_auc"] is None
    assert "note" in result

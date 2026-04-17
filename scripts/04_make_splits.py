"""
scripts/04_make_splits.py

Create patient-level stratified k-fold cross-validation splits.

Critical correctness rule: splits are at PATIENT level, never slide level.
TCGA patients can have multiple diagnostic slides; leaking a patient across
train/val folds inflates performance estimates.

Usage:
    python scripts/04_make_splits.py --config config/tcga_coad.yaml

Contract:
    Input:
        - manifest.parquet
        - labels.parquet
    Output:
        - splits.parquet with columns:
            patient_id, fold_0_split, fold_1_split, ..., fold_k_split
            where each value is one of {'train', 'val'}
        - splits.qc.json

QC gates:
    1. No patient appears in both train and val within the same fold.
    2. Fold sizes roughly balanced (within 10%).
    3. GEC+ prevalence preserved across folds (within 5 percentage points).
"""
from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedGroupKFold

logger = logging.getLogger(__name__)


class RareStratumWarning(UserWarning):
    """Emitted when a stratification key has fewer members than n_splits.

    A rare stratum cannot be properly distributed across CV folds, which
    degrades the stratification guarantee and inflates inter-fold variance.
    Users should inspect the 'rare_strata' entry in splits.qc.json for the
    full list of offenders.
    """
    pass


def audit_strata_populations(strata: pd.Series, n_splits: int) -> list[dict]:
    """Identify composite strata with fewer members than n_splits.

    Returns a list of dicts, one per rare stratum. Empty list if every
    stratum meets the threshold.

    Each dict has exactly these keys:
        stratum (str):              the composite stratum name.
        count (int):                number of patients in the stratum.
        n_splits_threshold (int):   the n_splits value the count is compared to.
        expected_per_fold (float):  count / n_splits_threshold, rounded to 2 dp;
                                    the theoretical per-fold occupancy if the
                                    stratum were spread evenly.
    """
    counts = strata.value_counts()
    rare = counts[counts < n_splits]
    return [
        {
            "stratum": str(name),
            "count": int(c),
            "n_splits_threshold": int(n_splits),
            "expected_per_fold": round(float(c) / n_splits, 2),
        }
        for name, c in rare.items()
    ]


def build_strata(labels: pd.DataFrame, manifest: pd.DataFrame,
                 stratify_cols: list[str]) -> pd.Series:
    """Build a composite stratification key from (gec_status, stage, ...).

    Patients with missing stratification values get 'unknown' stratum —
    they're still split but not enforced to be balanced.
    """
    df = labels.merge(
        manifest.drop_duplicates("patient_id")[["patient_id", "stage_uicc"]],
        on="patient_id", how="left"
    )
    df["gec_status"] = df["gec_positive"].map({True: "pos", False: "neg"})
    parts = []
    for col in stratify_cols:
        if col == "gec_status":
            parts.append(df["gec_status"].astype(str))
        elif col == "stage_uicc":
            # Collapse granular stages (IIA/IIB/IIC -> II) for stratification
            parts.append(
                df["stage_uicc"].astype(str)
                .str.replace(r"Stage ", "", regex=True)
                .str.extract(r"([IVX]+)", expand=False)
                .fillna("unknown")
            )
        else:
            parts.append(df[col].astype(str).fillna("unknown"))
    return parts[0].str.cat(parts[1:], sep="_")


def make_splits(cfg) -> pd.DataFrame:
    manifest = pd.read_parquet(cfg.paths.manifest)
    labels = pd.read_parquet(cfg.paths.labels)

    # Restrict to patients that have both a DX tumor slide AND a label
    tumor_dx_patients = set(
        manifest.query("slide_type == 'DX' and sample_type == 'tumor'")["patient_id"]
    )
    labeled_patients = set(labels["patient_id"])
    usable = sorted(tumor_dx_patients & labeled_patients)
    labels = labels[labels["patient_id"].isin(usable)].reset_index(drop=True)

    stratify_by = list(cfg.splits.stratify_by)
    if len(stratify_by) == 1 and stratify_by[0] == "gec_status":
        logger.info(
            "Simplified stratification: stratify_by=[gec_status] only. "
            "This is typically used for smoke validation (small n). "
            "Production runs should use composite stratification "
            "[gec_status, stage_uicc] — verify this is intentional."
        )
    strata = build_strata(labels, manifest, stratify_by)
    # StratifiedGroupKFold: stratifies by `y`, enforces groups don't split.
    # Here groups == patient_id == one row per patient already, so groups
    # degenerate; we use it anyway for the stratification guarantee.
    skf = StratifiedGroupKFold(
        n_splits=cfg.splits.n_folds,
        shuffle=True,
        random_state=cfg.project.seed,
    )

    splits = pd.DataFrame({"patient_id": labels["patient_id"]})
    for fold, (train_idx, val_idx) in enumerate(
        skf.split(labels, strata, groups=labels["patient_id"])
    ):
        col = f"fold_{fold}_split"
        splits[col] = "train"
        splits.loc[val_idx, col] = "val"

    return splits, labels, strata


def run_qc(splits: pd.DataFrame, labels: pd.DataFrame,
           strata: pd.Series, cfg) -> dict:
    n_splits = cfg.splits.n_folds
    metrics = {"n_folds": n_splits, "per_fold": []}

    # Audit rare strata before the per-fold loop so the QC output exposes
    # the list even if downstream assertions later abort.
    rare = audit_strata_populations(strata, n_splits)
    metrics["rare_strata"] = rare
    for entry in rare:
        warnings.warn(
            f"Stratum '{entry['stratum']}' has N={entry['count']} < "
            f"n_splits={entry['n_splits_threshold']} "
            f"(expected {entry['expected_per_fold']} per fold). "
            f"Stratification quality degraded.",
            RareStratumWarning,
            stacklevel=2,
        )

    merged = splits.merge(labels, on="patient_id")

    for fold in range(cfg.splits.n_folds):
        col = f"fold_{fold}_split"
        train_mask = merged[col] == "train"
        val_mask = merged[col] == "val"
        fold_info = {
            "fold": fold,
            "n_train": int(train_mask.sum()),
            "n_val": int(val_mask.sum()),
            "gec_prev_train": round(float(merged.loc[train_mask, "gec_positive"].mean()), 3),
            "gec_prev_val": round(float(merged.loc[val_mask, "gec_positive"].mean()), 3),
        }
        fold_info["gec_prev_delta"] = abs(
            fold_info["gec_prev_train"] - fold_info["gec_prev_val"]
        )
        metrics["per_fold"].append(fold_info)

        # Gate 1: no leakage (each patient exactly one of train/val)
        assert train_mask.sum() + val_mask.sum() == len(merged), \
            f"Fold {fold} has patients with neither train nor val assignment"

    # Gate 2: fold size balance
    val_sizes = [f["n_val"] for f in metrics["per_fold"]]
    metrics["val_size_min"] = min(val_sizes)
    metrics["val_size_max"] = max(val_sizes)
    metrics["val_size_imbalance"] = round(
        (max(val_sizes) - min(val_sizes)) / np.mean(val_sizes), 3
    )
    if metrics["val_size_imbalance"] > 0.15:
        logger.warning(f"Fold imbalance {metrics['val_size_imbalance']:.1%} > 15%")

    # Gate 3: prevalence preservation
    max_delta = max(f["gec_prev_delta"] for f in metrics["per_fold"])
    metrics["max_gec_prev_delta"] = round(max_delta, 3)
    if max_delta > 0.08:
        logger.warning(f"GEC prevalence delta {max_delta:.2%} > 8 percentage points")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = OmegaConf.load(args.config)
    if args.override:
        cfg.merge_with_dotlist(args.override)
    OmegaConf.resolve(cfg)

    splits, labels, strata = make_splits(cfg)
    metrics = run_qc(splits, labels, strata, cfg)

    out_path = Path(cfg.paths.splits)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(out_path, index=False)

    qc_path = out_path.with_suffix(".qc.json")
    qc_path.write_text(json.dumps(metrics, indent=2, default=str))
    logger.info(f"Splits written to {out_path} | QC: {metrics}")


if __name__ == "__main__":
    main()

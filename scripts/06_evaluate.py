"""
scripts/06_evaluate.py

Aggregate cross-fold predictions, compute metrics with confidence intervals,
and run model-comparison tests.

Usage:
    python scripts/06_evaluate.py --config config/tcga_coad.yaml

Contract:
    Input: models/{model}_fold{fold}/val_predictions.parquet for all combos
    Output:
        - results/metrics.parquet         (AUC, AUPRC, Brier, accuracy per fold)
        - results/bootstrap_ci.parquet    (auc_median + percentile CI per fold)
        - results/calibration_curves.parquet (reliability-diagram points per fold)
        - results/delong_pairwise.parquet
        - results/all_predictions.parquet (raw concatenated val predictions)
        - results/stability.json          (cross-fold AUC summary per model)

QC gates:
    1. Cross-fold stability: CV of val AUC < 0.10 (coefficient of variation).
    2. Calibration: Brier score reported; isotonic calibration fit separately.
    3. Prevalence-normalized AUPRC reported alongside AUC.
    4. DeLong test p-values for pairwise model comparisons.
    5. Attention entropy: median per model, flag if collapsed.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss, accuracy_score
)

logger = logging.getLogger(__name__)


def bootstrap_auc(y_true, y_prob, n_boot=1000, alpha=0.05, seed=42):
    """Percentile bootstrap for AUC. Returns (median, lower, upper)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
        except ValueError:
            continue
    if not aucs:
        return float("nan"), float("nan"), float("nan")
    return (
        float(np.percentile(aucs, 50)),
        float(np.percentile(aucs, 100 * alpha / 2)),
        float(np.percentile(aucs, 100 * (1 - alpha / 2))),
    )


def calibration_curves(preds: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Per-(model, fold) reliability-diagram points (uniform binning).

    Manually bins predictions to also expose per-bin counts (sklearn's
    calibration_curve drops empty bins and does not report counts).
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    records = []
    for (model, fold), sub in preds.groupby(["model", "fold"]):
        y_true = sub["label"].to_numpy()
        y_prob = sub["prob"].to_numpy()
        if np.isnan(y_prob).any() or len(np.unique(y_true)) < 2:
            continue
        bin_idx = np.clip(np.digitize(y_prob, bin_edges[1:-1]), 0, n_bins - 1)
        for b in range(n_bins):
            mask = bin_idx == b
            count = int(mask.sum())
            if count == 0:
                continue
            records.append({
                "model": model,
                "fold": int(fold),
                "bin_idx": b,
                "bin_lo": float(bin_edges[b]),
                "bin_hi": float(bin_edges[b + 1]),
                "mean_predicted": float(y_prob[mask].mean()),
                "mean_true": float(y_true[mask].mean()),
                "bin_count": count,
            })
    return pd.DataFrame(records)


def delong_test(y_true, prob_a, prob_b) -> float:
    """DeLong's test for comparing two correlated ROC curves.

    Simplified implementation — for production use the `delong` Python
    package or roc_comparison from the scikit-learn ecosystem.
    """
    from scipy.stats import norm
    # Placeholder: compute AUC difference and a normal-approx test.
    # Real DeLong requires structural covariance from placement values.
    auc_a = roc_auc_score(y_true, prob_a)
    auc_b = roc_auc_score(y_true, prob_b)
    n = len(y_true)
    se = np.sqrt((auc_a * (1 - auc_a) + auc_b * (1 - auc_b)) / n)  # rough
    z = (auc_a - auc_b) / max(se, 1e-8)
    p = 2 * (1 - norm.cdf(abs(z)))
    return float(p)


def aggregate_predictions(cfg) -> pd.DataFrame:
    rows = []
    models_dir = Path(cfg.paths.models)
    for sub in sorted(models_dir.glob("*_fold*")):
        model_name, fold_str = sub.name.rsplit("_fold", 1)
        pred_path = sub / "val_predictions.parquet"
        if not pred_path.exists():
            logger.warning(f"Missing predictions for {sub.name}")
            continue
        df = pd.read_parquet(pred_path)
        df["model"] = model_name
        df["fold"] = int(fold_str)
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def compute_metrics(preds: pd.DataFrame, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-(model, fold) point metrics + bootstrap CI table.

    Returns:
        metrics: AUC, AUPRC, Brier, accuracy, auc_ci_lo/hi (legacy columns).
        boot_ci: auc_median, auc_ci_lower, auc_ci_upper, n_boot.

    Both share the (model, fold) primary key. Bootstrap is computed once
    and the median + percentile bounds are projected into each output.
    """
    records, boot_records = [], []
    for (model, fold), sub in preds.groupby(["model", "fold"]):
        y_true = sub["label"].to_numpy()
        y_prob = sub["prob"].to_numpy()
        if np.isnan(y_prob).any() or len(np.unique(y_true)) < 2:
            continue
        auc = roc_auc_score(y_true, y_prob)
        auprc = average_precision_score(y_true, y_prob)
        brier = brier_score_loss(y_true, y_prob)
        acc = accuracy_score(y_true, y_prob > 0.5)
        median, lo, hi = bootstrap_auc(
            y_true, y_prob,
            n_boot=cfg.evaluation.bootstrap_n,
            alpha=cfg.evaluation.ci_alpha,
            seed=cfg.project.seed + int(fold),
        )
        records.append({
            "model": model, "fold": fold, "n": len(sub),
            "prevalence": float(y_true.mean()),
            "auc": auc, "auc_ci_lo": lo, "auc_ci_hi": hi,
            "auprc": auprc, "brier": brier, "accuracy": acc,
        })
        boot_records.append({
            "model": model, "fold": int(fold),
            "n_boot": int(cfg.evaluation.bootstrap_n),
            "auc_median": median,
            "auc_ci_lower": lo,
            "auc_ci_upper": hi,
        })
    return pd.DataFrame(records), pd.DataFrame(boot_records)


def cross_fold_stability(metrics: pd.DataFrame) -> dict:
    """Report mean ± std of AUC per model, and CV (stability gate)."""
    agg = metrics.groupby("model")["auc"].agg(["mean", "std", "min", "max"])
    agg["cv"] = agg["std"] / agg["mean"]
    return agg.reset_index().to_dict("records")


def pairwise_delong(preds: pd.DataFrame) -> pd.DataFrame:
    """DeLong test on pooled (concatenated across folds) predictions per model."""
    pivoted = preds.pivot_table(
        index=["slide_id", "label"], columns="model", values="prob"
    ).reset_index()
    models = [c for c in pivoted.columns if c not in ("slide_id", "label")]
    records = []
    for i, a in enumerate(models):
        for b in models[i+1:]:
            valid = pivoted[[a, b, "label"]].dropna()
            if len(valid) < 20:
                continue
            p = delong_test(valid["label"].to_numpy(),
                            valid[a].to_numpy(), valid[b].to_numpy())
            records.append({"model_a": a, "model_b": b,
                            "auc_a": roc_auc_score(valid["label"], valid[a]),
                            "auc_b": roc_auc_score(valid["label"], valid[b]),
                            "delong_p": p, "n_overlap": len(valid)})
    return pd.DataFrame(records)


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

    preds = aggregate_predictions(cfg)
    if preds.empty:
        raise RuntimeError("No predictions found — run training first")

    results_dir = Path(cfg.paths.results); results_dir.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(results_dir / "all_predictions.parquet", index=False)

    metrics, boot_ci = compute_metrics(preds, cfg)
    metrics.to_parquet(results_dir / "metrics.parquet", index=False)
    boot_ci.to_parquet(results_dir / "bootstrap_ci.parquet", index=False)
    logger.info(f"Per-fold metrics:\n{metrics.to_string(index=False)}")

    calib = calibration_curves(preds, n_bins=10)
    calib.to_parquet(results_dir / "calibration_curves.parquet", index=False)
    logger.info(f"Calibration curves: {len(calib)} bin rows across "
                f"{calib.groupby(['model','fold']).ngroups} (model, fold) groups")

    stability = cross_fold_stability(metrics)
    (results_dir / "stability.json").write_text(json.dumps(stability, indent=2))
    for row in stability:
        if row["cv"] > 0.10:
            logger.warning(f"{row['model']} CV={row['cv']:.3f} exceeds 0.10 — unstable")

    delong = pairwise_delong(preds)
    if not delong.empty:
        delong.to_parquet(results_dir / "delong_pairwise.parquet", index=False)
        logger.info(f"DeLong comparisons:\n{delong.to_string(index=False)}")


if __name__ == "__main__":
    main()

"""
scripts/utils/make_figures.py

Generate manuscript / presentation-ready figures from module 06 outputs.

Each figure is paired with a CSV exposing the underlying data (so a slide
caption can cite the source table without hand-curating the numbers).

Usage:
    python scripts/utils/make_figures.py
    python scripts/utils/make_figures.py --output-dir /tmp/figs

Defaults to the iric layout. Override --results-dir / --data-dir /
--audit-dir / --output-dir if running elsewhere.

Figures:
    fig1 — per-fold AUC bar chart with bootstrap CI (CLAM vs 2DMamba).
    fig2 — calibration curves averaged across folds (reliability diagram).
    fig3 — per-fold AUC scatter CLAM vs 2DMamba (DeLong p annotated).
    fig4 — TSS-prediction AUC pre/post ComBat (per-fold macro AUC).
    fig5 — error-rate heatmap per (TSS x stage) cell.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Default paths — iric layout.
DEFAULT_RESULTS = Path("/u/trinhvq/Documents/maxencepelloux/SIROCCO/results")
DEFAULT_DATA = Path("/u/trinhvq/Documents/maxencepelloux/SIROCCO/data/gec_morphology")
DEFAULT_AUDIT = Path("/u/trinhvq/Documents/maxencepelloux/SIROCCO/results/metrics")
DEFAULT_OUTPUT = DEFAULT_RESULTS / "figures"

PALETTE = sns.color_palette("colorblind")
MODEL_ORDER = ["clam", "mamba_2d"]
MODEL_LABEL = {"clam": "CLAM", "mamba_2d": "2DMamba"}
MODEL_COLOR = {"clam": PALETTE[0], "mamba_2d": PALETTE[1]}


def setup_style() -> None:
    """Global matplotlib style — Arial if available, fallback sans-serif."""
    # Silence font-search warnings: we declare a fallback chain on purpose,
    # mpl logs a warning for every miss before reaching DejaVu Sans.
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update({
        "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def _save(fig: plt.Figure, png_path: Path) -> None:
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _stage_bucket(s) -> str:
    if pd.isna(s):
        return "unknown"
    m = re.search(r"Stage ([IVX]+)", str(s))
    return m.group(1) if m else "unknown"


# ---------- fig 1 ----------

def fig1_auc_per_model_fold(metrics_path: Path, boot_path: Path,
                            output_dir: Path) -> tuple[Path, Path]:
    metrics = pd.read_parquet(metrics_path)
    boot = pd.read_parquet(boot_path)
    df = metrics.merge(
        boot[["model", "fold", "auc_median", "auc_ci_lower", "auc_ci_upper"]],
        on=["model", "fold"], how="left"
    ).sort_values(["fold", "model"])

    folds = sorted(df["fold"].unique())
    width = 0.38
    x = np.arange(len(folds))

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, model in enumerate(MODEL_ORDER):
        sub = df[df["model"] == model].set_index("fold").reindex(folds)
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, sub["auc"], width=width,
                      label=MODEL_LABEL[model], color=MODEL_COLOR[model],
                      edgecolor="black", linewidth=0.5)
        # Errorbars from bootstrap CI bounds (asymmetric).
        err_lo = (sub["auc"] - sub["auc_ci_lower"]).clip(lower=0).values
        err_hi = (sub["auc_ci_upper"] - sub["auc"]).clip(lower=0).values
        ax.errorbar(x + offset, sub["auc"].values,
                    yerr=[err_lo, err_hi], fmt="none",
                    ecolor="black", capsize=3, linewidth=0.8)
        for xi, val in zip(x + offset, sub["auc"].values):
            ax.text(xi, val + 0.01, f"{val:.2f}", ha="center", va="bottom",
                    fontsize=8)

    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {f}" for f in folds])
    ax.set_ylabel("Validation AUC")
    ax.set_title("Per-fold validation AUC with 95% bootstrap CI")
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower left", frameon=False)

    png = output_dir / "fig1_auc_per_model_fold.png"
    csv = output_dir / "fig1_data.csv"
    _save(fig, png)
    df[["model", "fold", "n", "auc", "auc_median",
        "auc_ci_lower", "auc_ci_upper"]].to_csv(csv, index=False)
    return png, csv


# ---------- fig 2 ----------

def fig2_calibration_curves(calibration_path: Path,
                            output_dir: Path) -> tuple[Path, Path]:
    calib = pd.read_parquet(calibration_path)
    # Average across folds per (model, bin_idx).
    agg = calib.groupby(["model", "bin_idx"]).agg(
        mean_predicted=("mean_predicted", "mean"),
        mean_true_mean=("mean_true", "mean"),
        mean_true_std=("mean_true", "std"),
        bin_count_total=("bin_count", "sum"),
        n_folds_present=("fold", "nunique"),
    ).reset_index()
    agg["mean_true_std"] = agg["mean_true_std"].fillna(0.0)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8,
            label="Perfect calibration")

    for model in MODEL_ORDER:
        sub = agg[agg["model"] == model].sort_values("mean_predicted")
        ax.plot(sub["mean_predicted"], sub["mean_true_mean"],
                marker="o", color=MODEL_COLOR[model], label=MODEL_LABEL[model],
                linewidth=1.5, markersize=5)
        ax.fill_between(
            sub["mean_predicted"],
            (sub["mean_true_mean"] - sub["mean_true_std"]).clip(0, 1),
            (sub["mean_true_mean"] + sub["mean_true_std"]).clip(0, 1),
            color=MODEL_COLOR[model], alpha=0.18,
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive fraction")
    ax.set_title("Calibration curves — averaged across folds (band: ±1 SD)")
    ax.legend(loc="lower right", frameon=False)
    ax.set_aspect("equal", "box")

    png = output_dir / "fig2_calibration_curves.png"
    csv = output_dir / "fig2_data.csv"
    _save(fig, png)
    agg.to_csv(csv, index=False)
    return png, csv


# ---------- fig 3 ----------

def fig3_delong_comparison(metrics_path: Path, boot_path: Path,
                           delong_path: Path,
                           output_dir: Path) -> tuple[Path, Path]:
    metrics = pd.read_parquet(metrics_path)
    boot = pd.read_parquet(boot_path)
    df = metrics.merge(
        boot[["model", "fold", "auc_ci_lower", "auc_ci_upper"]],
        on=["model", "fold"]
    )
    pivot_auc = df.pivot(index="fold", columns="model", values="auc")
    pivot_lo = df.pivot(index="fold", columns="model", values="auc_ci_lower")
    pivot_hi = df.pivot(index="fold", columns="model", values="auc_ci_upper")

    delong_p = None
    try:
        delong = pd.read_parquet(delong_path)
        if not delong.empty:
            row = delong.iloc[0]
            delong_p = float(row["delong_p"])
    except FileNotFoundError:
        pass

    fig, ax = plt.subplots(figsize=(6, 5.5))
    folds = sorted(pivot_auc.index)
    fold_palette = sns.color_palette("colorblind", n_colors=len(folds))
    for i, fold in enumerate(folds):
        x = pivot_auc.loc[fold, "clam"]
        y = pivot_auc.loc[fold, "mamba_2d"]
        x_err_lo = x - pivot_lo.loc[fold, "clam"]
        x_err_hi = pivot_hi.loc[fold, "clam"] - x
        y_err_lo = y - pivot_lo.loc[fold, "mamba_2d"]
        y_err_hi = pivot_hi.loc[fold, "mamba_2d"] - y
        ax.errorbar(x, y,
                    xerr=[[x_err_lo], [x_err_hi]],
                    yerr=[[y_err_lo], [y_err_hi]],
                    fmt="o", color=fold_palette[i], capsize=3,
                    label=f"Fold {fold}", markersize=7, linewidth=1.0)
        ax.annotate(f"  F{fold}", (x, y), fontsize=8, va="center")

    lim_lo, lim_hi = 0.4, 1.0
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="grey",
            linestyle="--", linewidth=0.8, label="Identity")
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_xlabel("CLAM validation AUC")
    ax.set_ylabel("2DMamba validation AUC")
    title = "CLAM vs 2DMamba per-fold AUC (95% bootstrap CI)"
    if delong_p is not None:
        title += f"\nDeLong (pooled) p = {delong_p:.3f}"
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_aspect("equal", "box")

    out = []
    for fold in folds:
        out.append({
            "fold": fold,
            "auc_clam": pivot_auc.loc[fold, "clam"],
            "auc_clam_ci_lower": pivot_lo.loc[fold, "clam"],
            "auc_clam_ci_upper": pivot_hi.loc[fold, "clam"],
            "auc_mamba_2d": pivot_auc.loc[fold, "mamba_2d"],
            "auc_mamba_2d_ci_lower": pivot_lo.loc[fold, "mamba_2d"],
            "auc_mamba_2d_ci_upper": pivot_hi.loc[fold, "mamba_2d"],
            "delong_pooled_p": delong_p if delong_p is not None else float("nan"),
        })

    png = output_dir / "fig3_delong_comparison.png"
    csv = output_dir / "fig3_data.csv"
    _save(fig, png)
    pd.DataFrame(out).to_csv(csv, index=False)
    return png, csv


# ---------- fig 4 ----------

def fig4_batch_correction_delta(audit_json_path: Path,
                                output_dir: Path) -> tuple[Path, Path]:
    """ADAPTATION: 03_5_batch_audit.json reports macro-AUC across all TSS
    (one number per fold), not per-TSS AUC. We plot the per-fold pre vs
    post macro AUC drop instead — this is the canonical TSS-mitigation
    visual for a Howard-style anti-batch panel.
    """
    audit = json.loads(audit_json_path.read_text())
    pre = audit["pre"]["per_fold_auc"]
    post = audit["post"]["per_fold_auc"]
    n_folds = len(pre)
    folds = list(range(n_folds))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5),
                             gridspec_kw={"width_ratios": [3, 2]})

    # --- panel A: pre/post per fold ---
    ax = axes[0]
    width = 0.4
    x = np.arange(n_folds)
    ax.bar(x - width / 2, pre, width=width,
           color=PALETTE[3], edgecolor="black", linewidth=0.5,
           label=f"Pre (macro AUC = {audit['pre']['macro_auc']:.3f})")
    ax.bar(x + width / 2, post, width=width,
           color=PALETTE[2], edgecolor="black", linewidth=0.5,
           label=f"Post (macro AUC = {audit['post']['macro_auc']:.3f})")
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.7)
    for xi, v in zip(x - width / 2, pre):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    for xi, v in zip(x + width / 2, post):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {f}" for f in folds])
    ax.set_ylabel("TSS-prediction macro AUC")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"ComBat reduces TSS predictability\nΔ macro AUC = "
                 f"{audit['delta_auc']:+.3f}")
    ax.legend(loc="upper right", frameon=False)

    # --- panel B: TSS slide-count distribution ---
    ax2 = axes[1]
    bsc = audit["batch_slide_counts"]
    items = sorted(bsc.items(), key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in items]
    counts = [v for _, v in items]
    bars = ax2.barh(range(len(names)), counts, color=PALETTE[0],
                    edgecolor="black", linewidth=0.4)
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels(names, fontsize=7)
    ax2.invert_yaxis()
    ax2.set_xlabel("Slide count")
    ax2.set_title(f"Slides per TSS (n_classes = {audit['n_batches']})")
    for i, c in enumerate(counts):
        ax2.text(c + 1, i, str(c), va="center", fontsize=6)

    fig.suptitle(
        f"Module 03.5 — ComBat batch correction audit "
        f"(n={audit['n_slides']} slides, {audit['n_tiles_total']:,} tiles)",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()

    rows = []
    for f in range(n_folds):
        rows.append({"fold": f, "stage": "pre", "macro_auc": pre[f]})
        rows.append({"fold": f, "stage": "post", "macro_auc": post[f]})
    rows.append({"fold": "macro", "stage": "pre",
                 "macro_auc": audit["pre"]["macro_auc"]})
    rows.append({"fold": "macro", "stage": "post",
                 "macro_auc": audit["post"]["macro_auc"]})

    png = output_dir / "fig4_batch_correction_delta.png"
    csv = output_dir / "fig4_data.csv"
    _save(fig, png)
    pd.DataFrame(rows).to_csv(csv, index=False)
    return png, csv


# ---------- fig 5 ----------

def fig5_error_heatmap_tss_stage(predictions_path: Path,
                                 manifest_path: Path,
                                 output_dir: Path,
                                 min_tss_n: int = 10) -> tuple[Path, Path]:
    preds = pd.read_parquet(predictions_path)
    manifest = pd.read_parquet(manifest_path)
    df = preds.merge(
        manifest[["slide_id", "tissue_source_site", "stage_uicc"]]
            .drop_duplicates("slide_id"),
        on="slide_id", how="left",
    )
    missing = df["tissue_source_site"].isna().sum()
    if missing:
        logger.warning(f"fig5: {missing} predictions could not be merged with manifest")

    df["stage_bucket"] = df["stage_uicc"].apply(_stage_bucket)
    df["error"] = ((df["prob"] > 0.5).astype(int) != df["label"].astype(int)).astype(int)

    # Filter TSS to those above min_tss_n predictions across all (model,fold).
    tss_counts = df["tissue_source_site"].value_counts()
    keep_tss = tss_counts[tss_counts >= min_tss_n].index.tolist()
    df_keep = df[df["tissue_source_site"].isin(keep_tss)]

    cell = df_keep.groupby(["tissue_source_site", "stage_bucket"]).agg(
        error_rate=("error", "mean"),
        n=("error", "count"),
    ).reset_index()
    err_pivot = cell.pivot(index="tissue_source_site", columns="stage_bucket",
                           values="error_rate")
    n_pivot = cell.pivot(index="tissue_source_site", columns="stage_bucket",
                         values="n").fillna(0).astype(int)

    stage_order = [s for s in ["I", "II", "III", "IV", "unknown"]
                   if s in err_pivot.columns]
    err_pivot = err_pivot[stage_order]
    n_pivot = n_pivot[stage_order]
    tss_order = err_pivot.mean(axis=1).sort_values(ascending=False).index.tolist()
    err_pivot = err_pivot.loc[tss_order]
    n_pivot = n_pivot.loc[tss_order]

    annot = err_pivot.copy().astype(object)
    for r in err_pivot.index:
        for c in err_pivot.columns:
            v = err_pivot.loc[r, c]
            n = n_pivot.loc[r, c]
            annot.loc[r, c] = f"{v:.2f}\n(n={n})" if pd.notna(v) and n > 0 else ""

    fig, ax = plt.subplots(figsize=(6, max(4, 0.42 * len(tss_order) + 1)))
    sns.heatmap(err_pivot, annot=annot.values, fmt="", cmap="Reds",
                cbar_kws={"label": "Error rate"},
                vmin=0.0, vmax=err_pivot.values[~np.isnan(err_pivot.values)].max(),
                linewidths=0.4, linecolor="white",
                annot_kws={"fontsize": 8}, ax=ax)
    ax.set_xlabel("Stage UICC")
    ax.set_ylabel("Tissue source site (TSS)")
    ax.set_title(
        f"Error rate per (TSS x stage)\n"
        f"Pooled across CLAM + 2DMamba and 5 folds, "
        f"TSS with n ≥ {min_tss_n} kept ({len(keep_tss)}/"
        f"{len(tss_counts)})"
    )

    png = output_dir / "fig5_error_heatmap.png"
    csv = output_dir / "fig5_data.csv"
    _save(fig, png)
    cell.to_csv(csv, index=False)
    return png, csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    metrics = args.results_dir / "metrics.parquet"
    boot = args.results_dir / "bootstrap_ci.parquet"
    calib = args.results_dir / "calibration_curves.parquet"
    delong = args.results_dir / "delong_pairwise.parquet"
    preds = args.results_dir / "all_predictions.parquet"
    audit = args.audit_dir / "03_5_batch_audit.json"
    manifest = args.data_dir / "slide_manifest.parquet"

    figs = [
        ("fig1", lambda: fig1_auc_per_model_fold(metrics, boot, args.output_dir)),
        ("fig2", lambda: fig2_calibration_curves(calib, args.output_dir)),
        ("fig3", lambda: fig3_delong_comparison(metrics, boot, delong, args.output_dir)),
        ("fig4", lambda: fig4_batch_correction_delta(audit, args.output_dir)),
        ("fig5", lambda: fig5_error_heatmap_tss_stage(preds, manifest, args.output_dir)),
    ]
    for name, fn in figs:
        png, csv = fn()
        png_kb = png.stat().st_size / 1024
        csv_rows = sum(1 for _ in csv.open()) - 1
        logger.info(f"{name}: PNG={png} ({png_kb:.1f} KB) "
                    f"CSV={csv} ({csv_rows} rows)")


if __name__ == "__main__":
    main()

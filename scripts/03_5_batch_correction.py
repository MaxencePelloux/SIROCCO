"""
scripts/03_5_batch_correction.py

Apply ComBat harmonization to UNI2-h embeddings and audit the residual
tissue-source-site (TSS) signal before and after correction.

Motivation
----------
TCGA-COAD slides come from ~30 tissue source sites. Site-specific staining
and scanning produce embeddings that encode site identity in ways downstream
MIL models can exploit, collapsing on external data (Howard et al. 2020;
Murchan et al. 2024). Mitigation stack: Macenko stain normalization during
tiling (module 02), then ComBat on embeddings here. Module 03 produces raw
features; this module produces the harmonized copy consumed by modules 04-06.

Usage
-----
    python scripts/03_5_batch_correction.py --config config/tcga_coad.yaml

Contract
--------
Input:
    - features/{slide_id}.h5            (module 03)
    - slide_manifest.parquet             (module 00, with tissue_source_site)
Output:
    - features_corrected/{slide_id}.h5
        Same datasets/attrs as module 03, plus:
            batch_corrected = True
            batch_label     = <TSS code>
            batch_corrected_at = <timestamp>
    - {paths.logs}/03_5_batch_audit.json
        {
          "pre":  {"macro_auc": 0.91, "per_fold_auc": [...], ...},
          "post": {"macro_auc": 0.53, ...},
          "delta_auc": 0.38,
          "n_slides": 383, "n_tiles_total": 412330,
          "n_batches": 29, "batch_slide_counts": {...},
        }

Pipeline
--------
1. Load all slide embeddings into a single (D, total_tiles) matrix with a
   per-tile batch vector (each tile inherits its slide's TSS).
2. Pre-correction audit: mean-pool per slide, predict TSS via k-fold
   stratified CV logistic regression (PCA-50 + multinomial LR), report
   macro OvR AUC.
3. Fit parametric ComBat (see gec_morphology.batch.combat).
4. Post-correction audit: same as step 2 on corrected embeddings.
5. Write per-slide corrected HDF5s.

QC gates
--------
1. Manifest has `tissue_source_site` populated for every slide (hard).
2. A feature HDF5 exists for every manifest slide (hard).
3. No NaN/Inf in the corrected embeddings (hard).
4. Per-slide tile counts and embedding dim are preserved (hard).
5. Pre-correction macro TSS AUC > 0.65 (soft — otherwise no batch effect).
6. Post-correction AUC drops by at least 0.10 (soft — correction did something).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from gec_morphology.batch.combat import parametric_combat

logger = logging.getLogger(__name__)


# ---------- I/O helpers ----------

def load_slide_embeddings(
    features_dir: Path, slide_ids: list[str]
) -> tuple[list[np.ndarray], list[dict]]:
    """Load each slide's embeddings + metadata from HDF5.

    Returns parallel lists: ``embeddings[i]`` has shape (n_tiles_i, D), and
    ``meta[i]`` holds ``{'slide_id', 'coords', 'tile_idx', 'attrs': dict}``.
    """
    per_slide_emb: list[np.ndarray] = []
    per_slide_meta: list[dict] = []
    for sid in slide_ids:
        h5 = features_dir / f"{sid}.h5"
        if not h5.exists():
            raise FileNotFoundError(f"Missing feature file for {sid}: {h5}")
        with h5py.File(h5, "r") as f:
            # Trident writes "features"; legacy module-03 wrote "embeddings".
            key = "features" if "features" in f else "embeddings"
            emb = f[key][...]
            coords = f["coords"][...]
            # tile_idx is a legacy module-03 field; Trident does not produce
            # it. Synthesize as arange(N) when absent so the metadata slot
            # is always populated for downstream consumers.
            if "tile_idx" in f:
                tile_idx = f["tile_idx"][...]
            else:
                tile_idx = np.arange(len(emb), dtype=np.int32)
            attrs = {k: f.attrs[k] for k in f.attrs.keys()}
        per_slide_emb.append(np.asarray(emb, dtype=np.float32))
        per_slide_meta.append({
            "slide_id": sid,
            "coords": coords,
            "tile_idx": tile_idx,
            "attrs": attrs,
        })
    return per_slide_emb, per_slide_meta


def write_corrected_slide(
    out_dir: Path,
    meta: dict,
    corrected_emb: np.ndarray,
    batch_label: str,
    audit_pre_auc: float | None,
    audit_post_auc: float | None,
) -> Path:
    """Write a corrected feature HDF5 mirroring the module-03 schema."""
    out_path = out_dir / f"{meta['slide_id']}.h5"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        # Write under "features" (Trident-aligned convention). Downstream
        # readers (dataset.py) accept either "features" or "embeddings".
        f.create_dataset(
            "features", data=corrected_emb.astype(np.float32),
            compression="gzip", compression_opts=4,
        )
        f.create_dataset(
            "coords", data=meta["coords"],
            compression="gzip", compression_opts=4,
        )
        f.create_dataset("tile_idx", data=meta["tile_idx"])
        for k, v in meta["attrs"].items():
            f.attrs[k] = v
        f.attrs["batch_corrected"] = True
        f.attrs["batch_label"] = str(batch_label)
        f.attrs["batch_corrected_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        f.attrs["audit_pre_tss_auc"] = (
            float(audit_pre_auc) if audit_pre_auc is not None else float("nan")
        )
        f.attrs["audit_post_tss_auc"] = (
            float(audit_post_auc) if audit_post_auc is not None else float("nan")
        )
    return out_path


# ---------- TSS-prediction audit ----------

def audit_tss_prediction(
    slide_pooled: np.ndarray,
    slide_tss: np.ndarray,
    n_folds: int,
    seed: int,
    min_per_class: int,
    n_pca_components: int = 50,
) -> dict:
    """Predict TSS from per-slide mean-pooled embeddings via k-fold CV.

    Why per-slide, not per-tile: tiles from one slide are not independent, so
    per-tile CV wildly inflates AUC by letting the classifier memorize
    slide-level features. Per-slide pooling gives one observation per slide,
    which is the unit we actually care about for batch-effect assessment.

    Classes with fewer than ``min_per_class`` slides are dropped from CV
    (stratified k-fold needs ≥ n_folds members per class for a valid split).
    Per-fold macro one-vs-rest AUC is averaged across folds.
    """
    slide_pooled = np.asarray(slide_pooled)
    slide_tss = np.asarray(slide_tss)
    n_slides = len(slide_pooled)

    unique, counts = np.unique(slide_tss, return_counts=True)
    keep = unique[counts >= min_per_class]
    mask = np.isin(slide_tss, keep)
    X, y = slide_pooled[mask], slide_tss[mask]
    n_classes_in_cv = int(len(np.unique(y)))

    if n_classes_in_cv < 2 or len(X) < n_folds * 2:
        return {
            "macro_auc": None,
            "per_fold_auc": [],
            "n_slides_total": int(n_slides),
            "n_slides_in_cv": int(len(X)),
            "n_classes_total": int(len(unique)),
            "n_classes_in_cv": n_classes_in_cv,
            "note": "insufficient data for k-fold CV",
        }

    n_pca = int(min(n_pca_components, X.shape[1], len(X) - 1))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    per_fold_auc: list[float] = []
    for tr, vl in skf.split(X, y):
        pipe = Pipeline([
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=n_pca, random_state=seed)),
            ("lr", LogisticRegression(
                max_iter=2000, C=1.0, random_state=seed, solver="lbfgs",
            )),
        ])
        pipe.fit(X[tr], y[tr])
        train_classes = pipe.classes_
        v_mask = np.isin(y[vl], train_classes)
        if v_mask.sum() < 2:
            continue
        proba = pipe.predict_proba(X[vl][v_mask])
        y_val = y[vl][v_mask]
        # OvR AUC per class, then macro-average. Skip classes absent from val.
        aucs = []
        for i, c in enumerate(train_classes):
            y_bin = (y_val == c).astype(int)
            if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
                continue
            aucs.append(float(roc_auc_score(y_bin, proba[:, i])))
        if aucs:
            per_fold_auc.append(float(np.mean(aucs)))

    return {
        "macro_auc": float(np.mean(per_fold_auc)) if per_fold_auc else None,
        "per_fold_auc": [round(a, 4) for a in per_fold_auc],
        "n_slides_total": int(n_slides),
        "n_slides_in_cv": int(len(X)),
        "n_classes_total": int(len(unique)),
        "n_classes_in_cv": n_classes_in_cv,
        "min_per_class": int(min_per_class),
        "n_pca_components": n_pca,
    }


# ---------- Core driver ----------

def run_batch_correction(cfg) -> dict:
    manifest = pd.read_parquet(cfg.paths.manifest)
    if "tissue_source_site" not in manifest.columns:
        raise ValueError(
            "Manifest lacks `tissue_source_site`. Re-run module 00 with the "
            "TSS-aware version of scripts/00_setup_manifest.py."
        )

    features_dir = Path(cfg.paths.features)
    out_dir = Path(cfg.paths.features_corrected)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Restrict to slides that actually have a features file — this is the
    # intersection module 03 could produce. Fail loudly on the discrepancy.
    h5_paths = manifest["slide_id"].apply(
        lambda s: features_dir / f"{s}.h5"
    )
    present = h5_paths.apply(Path.exists)
    missing = manifest[~present]
    if len(missing) > 0:
        raise FileNotFoundError(
            f"{len(missing)} slides in manifest lack feature files in "
            f"{features_dir}; first: {missing['slide_id'].head(5).tolist()}"
        )
    slide_ids: list[str] = manifest["slide_id"].tolist()

    tss_per_slide = (
        manifest.set_index("slide_id").loc[slide_ids, "tissue_source_site"]
        .to_numpy()
    )
    if pd.isna(tss_per_slide).any():
        n_nan = int(pd.isna(tss_per_slide).sum())
        raise ValueError(f"{n_nan} slides have missing tissue_source_site")

    # --- Load embeddings ---
    t0 = time.time()
    logger.info(
        f"Loading embeddings for {len(slide_ids)} slides from {features_dir}"
    )
    per_slide_emb, per_slide_meta = load_slide_embeddings(features_dir, slide_ids)
    sizes = np.array([e.shape[0] for e in per_slide_emb])
    embedding_dim = per_slide_emb[0].shape[1]
    if not all(e.shape[1] == embedding_dim for e in per_slide_emb):
        raise ValueError("Inconsistent embedding dimensions across slides")
    logger.info(
        f"Loaded {int(sizes.sum())} total tiles, dim={embedding_dim}, "
        f"in {time.time() - t0:.1f}s"
    )

    # --- Pre-correction audit ---
    slide_pooled_pre = np.stack([e.mean(axis=0) for e in per_slide_emb])
    logger.info("Running pre-correction TSS audit...")
    pre = audit_tss_prediction(
        slide_pooled_pre, tss_per_slide,
        n_folds=int(cfg.batch_correction.audit.n_folds),
        seed=int(cfg.project.seed),
        min_per_class=int(cfg.batch_correction.audit.min_samples_per_class),
        n_pca_components=int(cfg.batch_correction.audit.n_pca_components),
    )
    logger.info(f"Pre-correction TSS macro AUC: {pre.get('macro_auc')}")

    # --- ComBat on stacked tile matrix ---
    per_tile_batch = np.repeat(tss_per_slide, sizes)
    stacked = np.concatenate(per_slide_emb, axis=0).T  # (D, total_tiles)
    logger.info(
        f"Running ComBat on matrix of shape {stacked.shape} "
        f"with {len(np.unique(per_tile_batch))} batches..."
    )
    t0 = time.time()
    corrected = parametric_combat(stacked, per_tile_batch)
    logger.info(f"ComBat completed in {time.time() - t0:.1f}s")
    corrected = corrected.T  # back to (total_tiles, D)

    if not np.isfinite(corrected).all():
        n_bad = int((~np.isfinite(corrected)).sum())
        raise ValueError(
            f"ComBat produced {n_bad} non-finite values — aborting"
        )

    # Split back per slide.
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    per_slide_corrected = [
        corrected[offsets[i]:offsets[i + 1]].astype(np.float32)
        for i in range(len(slide_ids))
    ]

    # --- Post-correction audit ---
    slide_pooled_post = np.stack([e.mean(axis=0) for e in per_slide_corrected])
    logger.info("Running post-correction TSS audit...")
    post = audit_tss_prediction(
        slide_pooled_post, tss_per_slide,
        n_folds=int(cfg.batch_correction.audit.n_folds),
        seed=int(cfg.project.seed),
        min_per_class=int(cfg.batch_correction.audit.min_samples_per_class),
        n_pca_components=int(cfg.batch_correction.audit.n_pca_components),
    )
    logger.info(f"Post-correction TSS macro AUC: {post.get('macro_auc')}")

    # --- Write per-slide corrected features ---
    logger.info(f"Writing corrected features to {out_dir}")
    for meta, emb, tss in zip(per_slide_meta, per_slide_corrected, tss_per_slide):
        write_corrected_slide(
            out_dir, meta, emb,
            batch_label=str(tss),
            audit_pre_auc=pre.get("macro_auc"),
            audit_post_auc=post.get("macro_auc"),
        )

    batch_counts = (
        pd.Series(tss_per_slide).value_counts().sort_index().to_dict()
    )
    delta = None
    if pre.get("macro_auc") is not None and post.get("macro_auc") is not None:
        delta = round(pre["macro_auc"] - post["macro_auc"], 4)

    return {
        "pre": pre,
        "post": post,
        "delta_auc": delta,
        "n_slides": len(slide_ids),
        "n_tiles_total": int(sizes.sum()),
        "embedding_dim": int(embedding_dim),
        "n_batches": int(len(batch_counts)),
        "batch_slide_counts": {str(k): int(v) for k, v in batch_counts.items()},
        "output_dir": str(out_dir),
    }


def run_qc(report: dict) -> None:
    """Apply soft gates to the audit report; log warnings, do not raise."""
    pre = report["pre"].get("macro_auc")
    post = report["post"].get("macro_auc")
    if pre is not None and pre < 0.65:
        logger.warning(
            f"Pre-correction TSS AUC={pre:.3f} is low (<0.65); batch effect "
            "may already be weak — ComBat may add noise without gain."
        )
    if pre is not None and post is not None:
        drop = pre - post
        if drop < 0.10:
            logger.warning(
                f"TSS AUC only dropped {drop:.3f} (<0.10); ComBat may not "
                "have fully neutralized batch effects — check class balance "
                "and tile counts per TSS."
            )
        else:
            logger.info(f"TSS AUC drop: {drop:.3f} (pre {pre:.3f} → post {post:.3f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--override", nargs="*", default=[],
                        help="OmegaConf-style overrides, e.g. paths.root=/tmp/x")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = OmegaConf.load(args.config)
    if args.override:
        cfg.merge_with_dotlist(args.override)
    OmegaConf.resolve(cfg)

    report = run_batch_correction(cfg)
    run_qc(report)

    qc_path = Path(cfg.paths.logs) / "03_5_batch_audit.json"
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    qc_path.write_text(json.dumps(report, indent=2, default=str))
    logger.info(f"Wrote batch-correction audit to {qc_path}")


if __name__ == "__main__":
    main()

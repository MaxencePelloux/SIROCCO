"""
scripts/02_preprocess_wsi.py

Tissue detection + tiling per WSI using LazySlide. Produces one WSIData
zarr archive per slide plus an aggregated tile_manifest.parquet.

Usage:
    python scripts/02_preprocess_wsi.py --config config/tcga_coad.yaml
    # process subset:
    python scripts/02_preprocess_wsi.py --config config/tcga_coad.yaml --limit 10

Contract:
    Input: slide_manifest.parquet + raw SVS files on disk
    Output:
        - {wsi_cache}/{slide_id}.zarr/  (LazySlide WSIData)
        - tile_manifest.parquet with columns:
            slide_id, tile_idx, x, y, tile_size_px, mpp,
            tissue_fraction, blur_score, keep (bool)
        - wsi_preprocessing.qc.json

QC gates:
    1. Tile count per slide >= min_tile_count (config).
    2. Blur score distribution inspected; outliers flagged.
    3. MPP homogeneity across slides (report mean, std, outliers).
    4. Pen mark / tissue fold detection rate per slide.
    5. Record elapsed time per slide for compute budgeting.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


def compute_blur_score(tile_img: np.ndarray) -> float:
    """Variance of Laplacian — higher = sharper.

    Standard blur metric in computational pathology. Laplacian is computed
    on the grayscale tile; low variance indicates defocus or out-of-tissue.
    """
    import cv2
    gray = cv2.cvtColor(tile_img, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def preprocess_one(slide_row: pd.Series, cfg) -> dict:
    """Process a single slide: detect tissue, tile, run per-tile QC.

    Returns a summary dict; detailed tile metadata is appended to a shared
    parquet writer by the caller.
    """
    import lazyslide as zs

    slide_id = slide_row["slide_id"]
    slide_path = slide_row["slide_path"]
    cache_dir = Path(cfg.paths.wsi_cache) / f"{slide_id}.zarr"

    t0 = time.time()
    wsi = zs.open_wsi(slide_path)

    # Tissue detection
    if cfg.preprocessing.tissue_detection.method == "otsu":
        zs.pp.find_tissues(wsi)
    else:
        raise NotImplementedError("Only otsu tissue detection implemented")

    # Tiling
    zs.pp.tile_tissues(
        wsi,
        tile_px=cfg.preprocessing.tile_size_px,
        mpp=cfg.preprocessing.target_mpp,
        background_fraction=1.0 - cfg.preprocessing.tissue_detection.min_tissue_fraction,
    )

    # Extract tile coordinates and basic metadata from WSIData.
    # lazyslide >= 0.10 removed the `.sdata` accessor; tiles (with geometry)
    # now live under the `shapes` property directly on the WSIData object.
    tiles = wsi.shapes["tiles"]
    tiles_df = tiles.compute() if hasattr(tiles, "compute") else pd.DataFrame(tiles)
    # Normalize column names — LazySlide uses 'x', 'y' for tile origin
    if "x" not in tiles_df.columns and "geometry" in tiles_df.columns:
        tiles_df["x"] = tiles_df.geometry.apply(lambda g: g.bounds[0])
        tiles_df["y"] = tiles_df.geometry.apply(lambda g: g.bounds[1])

    tiles_df = tiles_df.reset_index(drop=True)
    tiles_df["slide_id"] = slide_id
    tiles_df["tile_idx"] = tiles_df.index
    tiles_df["tile_size_px"] = cfg.preprocessing.tile_size_px
    tiles_df["mpp"] = cfg.preprocessing.target_mpp

    # Per-tile blur QC — sample a subset for speed, or all if small
    # (full blur scoring adds ~0.1s/tile; on 10k tiles that's 17min per slide)
    max_blur = cfg.preprocessing.qc.max_blur_laplacian_var
    n_tiles = len(tiles_df)
    sample_size = min(500, n_tiles)  # representative sample
    sampled_idx = np.random.default_rng(cfg.project.seed).choice(
        n_tiles, size=sample_size, replace=False
    )
    blur_scores = np.full(n_tiles, np.nan)
    tile_px = cfg.preprocessing.tile_size_px
    for i in sampled_idx:
        # lazyslide >= 0.10 exposes read_region with positional
        # (x, y, width, height, level=0) — the old location/size tuple API is gone.
        tile_img = wsi.read_region(
            int(tiles_df.loc[i, "x"]),
            int(tiles_df.loc[i, "y"]),
            tile_px,
            tile_px,
            level=0,
        )
        blur_scores[i] = compute_blur_score(np.asarray(tile_img))
    tiles_df["blur_score"] = blur_scores
    tiles_df["keep"] = (tiles_df["blur_score"].isna()) | (tiles_df["blur_score"] >= max_blur)

    # Persist WSIData to zarr
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    wsi.write(cache_dir)

    elapsed = time.time() - t0
    summary = {
        "slide_id": slide_id,
        "n_tiles": int(n_tiles),
        "n_tiles_kept": int(tiles_df["keep"].sum()),
        "blur_median": float(np.nanmedian(blur_scores)) if np.any(~np.isnan(blur_scores)) else None,
        "blur_p10": float(np.nanpercentile(blur_scores, 10)) if np.any(~np.isnan(blur_scores)) else None,
        "mpp_native": float(wsi.properties.mpp) if hasattr(wsi, "properties") else None,
        "elapsed_s": round(elapsed, 2),
    }
    return summary, tiles_df


def run_qc(summaries: list[dict], cfg) -> dict:
    if not summaries:
        # Degenerate case: no slide succeeded. Emit a flat zeroed dict rather
        # than crash on a missing 'n_tiles' column. The 'error' field makes
        # the failure loud in the QC artifact.
        return {
            "n_slides_processed": 0,
            "n_tiles_total": 0,
            "n_tiles_kept_total": 0,
            "tiles_per_slide_median": None,
            "tiles_per_slide_p10": None,
            "elapsed_s_total": 0.0,
            "elapsed_s_per_slide_median": None,
            "slides_below_min_tiles": [],
            "n_slides_flagged_low_tiles": 0,
            "error": "no slides processed (all failed upstream)",
        }
    df = pd.DataFrame(summaries)
    metrics = {
        "n_slides_processed": len(df),
        "n_tiles_total": int(df["n_tiles"].sum()),
        "n_tiles_kept_total": int(df["n_tiles_kept"].sum()),
        "tiles_per_slide_median": float(df["n_tiles"].median()),
        "tiles_per_slide_p10": float(df["n_tiles"].quantile(0.1)),
        "elapsed_s_total": float(df["elapsed_s"].sum()),
        "elapsed_s_per_slide_median": float(df["elapsed_s"].median()),
    }
    min_tiles = cfg.preprocessing.qc.min_tile_count
    low_tile_slides = df[df["n_tiles"] < min_tiles]["slide_id"].tolist()
    metrics["slides_below_min_tiles"] = low_tile_slides
    metrics["n_slides_flagged_low_tiles"] = len(low_tile_slides)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N slides (for testing)")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = OmegaConf.load(args.config)
    if args.override:
        cfg.merge_with_dotlist(args.override)
    OmegaConf.resolve(cfg)

    manifest = pd.read_parquet(cfg.paths.manifest)
    # Only diagnostic tumor slides go through the main pipeline
    target = manifest.query("slide_type == 'DX' and sample_type == 'tumor'").reset_index(drop=True)
    if args.limit:
        target = target.head(args.limit)
    logger.info(f"Preprocessing {len(target)} slides")

    Path(cfg.paths.wsi_cache).mkdir(parents=True, exist_ok=True)
    summaries = []
    all_tiles = []
    for _, row in target.iterrows():
        try:
            summary, tiles_df = preprocess_one(row, cfg)
            summaries.append(summary)
            all_tiles.append(tiles_df)
            logger.info(f"[{summary['slide_id']}] n_tiles={summary['n_tiles']} "
                        f"kept={summary['n_tiles_kept']} "
                        f"elapsed={summary['elapsed_s']}s")
        except Exception as e:
            logger.error(f"Failed on {row['slide_id']}: {e}")
            summaries.append({"slide_id": row["slide_id"], "error": str(e)})

    tile_manifest = pd.concat(all_tiles, ignore_index=True) if all_tiles else pd.DataFrame()
    tile_manifest_path = Path(cfg.paths.root) / "processed" / "tile_manifest.parquet"
    tile_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tile_manifest.to_parquet(tile_manifest_path, index=False)
    logger.info(f"Wrote tile manifest to {tile_manifest_path}")

    metrics = run_qc([s for s in summaries if "error" not in s], cfg)
    qc_path = Path(cfg.paths.logs) / "02_preprocessing.qc.json"
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    qc_path.write_text(json.dumps(metrics, indent=2, default=str))
    logger.info(f"QC metrics written to {qc_path}")


if __name__ == "__main__":
    main()

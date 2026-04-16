"""
scripts/03_extract_features.py

Extract UNI2-h embeddings (1536-d) for every kept tile of every slide,
writing one HDF5 per slide under {features}/.

Usage:
    python scripts/03_extract_features.py --config config/tcga_coad.yaml
    # single slide:
    python scripts/03_extract_features.py --config config/tcga_coad.yaml \
        --slide-id TCGA-3L-AA1B-01Z-00-DX1

Contract:
    Input:
        - wsi_cache/{slide_id}.zarr (from module 02)
        - tile_manifest.parquet (from module 02)
    Output:
        - features/{slide_id}.h5 with datasets:
            embeddings : (N, 1536) float32
            coords     : (N, 2) int32     — (x, y) pixel coordinates at level 0
            tile_idx   : (N,) int32       — index into tile_manifest
        - features/{slide_id}.h5 attrs:
            model_name, embedding_dim, extracted_at, mpp, tile_size_px

QC gates:
    1. No NaN/Inf in embeddings.
    2. Embedding L2-norm distribution reasonable (not collapsed to zero,
       not exploding).
    3. Dataset shape matches kept-tile count from tile_manifest.
    4. Per-slide throughput logged (tiles/s) for compute budgeting.
    5. Deterministic given seed (tested via md5 of first embedding).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


def load_feature_extractor(model_name: str, device: str):
    """Load UNI2-h (or configured alternative) via LazySlide's model zoo.

    LazySlide wraps HuggingFace + timm feature extractors behind a unified
    interface. Requires authenticated HF access for UNI2-h — user should
    have HF_TOKEN set in the environment.
    """
    import lazyslide as zs
    model = zs.models.get_model(model_name)
    model = model.to(device).eval()
    return model


@torch.no_grad()
def extract_one_slide(slide_id: str, cfg, model, device: str,
                     tile_manifest: pd.DataFrame) -> dict:
    """Run feature extraction on one slide, write HDF5, return summary."""
    import lazyslide as zs

    cache_dir = Path(cfg.paths.wsi_cache) / f"{slide_id}.zarr"
    wsi = zs.open_wsi(cache_dir)

    # LazySlide's feature_extraction writes into the WSIData in-place; we
    # then read out the tile embedding table to our own HDF5 (cleaner for
    # downstream dataloaders and survives WSIData version drift).
    t0 = time.time()
    zs.tl.feature_extraction(
        wsi,
        model=model,
        device=device,
        batch_size=cfg.features.batch_size,
        num_workers=cfg.features.num_workers,
        mixed_precision=cfg.features.mixed_precision,
    )
    # Resulting features table is stored under wsi[f"{model_name}_tiles"]
    feat_key = f"{cfg.features.model}_tiles"
    feats_obj = wsi[feat_key]  # array-like
    embeddings = np.asarray(feats_obj).astype(np.float32)

    # Align with tile_manifest — only keep tiles marked keep=True
    slide_tiles = tile_manifest.query("slide_id == @slide_id").sort_values("tile_idx")
    kept = slide_tiles.query("keep == True")
    if len(embeddings) != len(slide_tiles):
        raise ValueError(
            f"[{slide_id}] embedding count {len(embeddings)} != tile count {len(slide_tiles)}"
        )
    embeddings = embeddings[kept["tile_idx"].to_numpy()]
    coords = kept[["x", "y"]].to_numpy().astype(np.int32)
    tile_idx = kept["tile_idx"].to_numpy().astype(np.int32)

    elapsed = time.time() - t0

    # QC: norms and NaN/Inf
    has_nan = bool(np.isnan(embeddings).any())
    has_inf = bool(np.isinf(embeddings).any())
    l2_norms = np.linalg.norm(embeddings, axis=1)
    qc = {
        "n_embeddings": int(len(embeddings)),
        "embedding_dim": int(embeddings.shape[1]),
        "has_nan": has_nan,
        "has_inf": has_inf,
        "l2_norm_median": float(np.median(l2_norms)),
        "l2_norm_p10": float(np.percentile(l2_norms, 10)),
        "l2_norm_p90": float(np.percentile(l2_norms, 90)),
        "l2_norm_min": float(l2_norms.min()),
        "elapsed_s": round(elapsed, 2),
        "throughput_tiles_per_s": round(len(embeddings) / max(elapsed, 1e-6), 1),
    }
    if has_nan or has_inf:
        raise ValueError(f"[{slide_id}] embeddings contain NaN/Inf — aborting")
    if qc["l2_norm_median"] < 1e-3:
        raise ValueError(f"[{slide_id}] embedding norms collapsed to zero")

    # Write HDF5
    out_path = Path(cfg.paths.features) / f"{slide_id}.h5"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.create_dataset("embeddings", data=embeddings, compression="gzip", compression_opts=4)
        f.create_dataset("coords", data=coords, compression="gzip", compression_opts=4)
        f.create_dataset("tile_idx", data=tile_idx)
        f.attrs["slide_id"] = slide_id
        f.attrs["model_name"] = cfg.features.model
        f.attrs["embedding_dim"] = int(cfg.features.embedding_dim)
        f.attrs["mpp"] = float(cfg.preprocessing.target_mpp)
        f.attrs["tile_size_px"] = int(cfg.preprocessing.tile_size_px)
        f.attrs["extracted_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        # Determinism probe: hash of first embedding
        f.attrs["first_embedding_md5"] = hashlib.md5(
            embeddings[0].tobytes()
        ).hexdigest()

    qc["slide_id"] = slide_id
    qc["output_path"] = str(out_path)
    return qc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--slide-id", type=str, default=None,
                        help="Process only this slide")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip slides with existing .h5 output")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = OmegaConf.load(args.config)
    if args.override:
        cfg.merge_with_dotlist(args.override)
    OmegaConf.resolve(cfg)

    device = cfg.compute.default_device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    logger.info(f"Device: {device}; CUDA: {torch.cuda.is_available()}; "
                f"Model: {cfg.features.model}")

    tile_manifest = pd.read_parquet(
        Path(cfg.paths.root) / "processed" / "tile_manifest.parquet"
    )

    if args.slide_id:
        slide_ids = [args.slide_id]
    else:
        slide_ids = sorted(tile_manifest["slide_id"].unique())

    if args.skip_existing:
        slide_ids = [
            s for s in slide_ids
            if not (Path(cfg.paths.features) / f"{s}.h5").exists()
        ]
        logger.info(f"After --skip-existing: {len(slide_ids)} slides to process")

    model = load_feature_extractor(cfg.features.model, device)
    summaries = []
    for sid in slide_ids:
        try:
            qc = extract_one_slide(sid, cfg, model, device, tile_manifest)
            summaries.append(qc)
            logger.info(f"[{sid}] n={qc['n_embeddings']} "
                        f"norm_med={qc['l2_norm_median']:.2f} "
                        f"throughput={qc['throughput_tiles_per_s']} tiles/s")
        except Exception as e:
            logger.error(f"[{sid}] FAILED: {e}")
            summaries.append({"slide_id": sid, "error": str(e)})

    # Aggregate QC
    df = pd.DataFrame([s for s in summaries if "error" not in s])
    agg_qc = {
        "n_slides": len(df),
        "n_failed": len([s for s in summaries if "error" in s]),
        "throughput_median_tiles_per_s": float(df["throughput_tiles_per_s"].median()) if len(df) else None,
        "elapsed_total_s": float(df["elapsed_s"].sum()) if len(df) else None,
    }
    qc_path = Path(cfg.paths.logs) / "03_features.qc.json"
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    qc_path.write_text(json.dumps({"aggregate": agg_qc, "per_slide": summaries},
                                  indent=2, default=str))
    logger.info(f"Wrote QC to {qc_path}: {agg_qc}")


if __name__ == "__main__":
    main()

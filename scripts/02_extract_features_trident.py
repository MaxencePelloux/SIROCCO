"""
scripts/02_extract_features_trident.py

Dispatch tile discovery + UNI2-h feature extraction to Trident (Mahmood Lab)
running in a separate `sirocco-trident` conda environment.

Rationale: Trident honors the target MPP correctly (via --mag), while our
previous lazyslide-based pipeline did not (see TECH_DEBT B17). Trident also
ships tissue segmentation models and produces a well-structured per-slide h5
containing both `coords` (N, 2 int64) and `features` (N, 1536 float32).

Replaces:
  - scripts/02_preprocess_wsi.py    (tile discovery + tissue mask)
  - scripts/03_extract_features.py  (UNI2-h feature extraction)

Contract:
    Input:
        - cfg.paths.wsi_dir                 (SVS files)
        - cfg.paths.features                (symlink target; downstream reads this)
        - cfg.paths.logs                    (QC JSON goes here)
        - cfg.preprocessing.target_mpp      (0.5 → 20× equivalent)
        - cfg.preprocessing.tile_size_px
        - cfg.features.model                (e.g. 'uni2h' → Trident encoder 'uni_v2')
    Output:
        - Trident job_dir at {cfg.paths.root}/trident_output/
        - Symlink cfg.paths.features → trident's features_{encoder} subdir
        - {cfg.paths.logs}/trident_qc.json (summary + Trident SHA)

Usage:
    python scripts/02_extract_features_trident.py --config config/iric.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

# The Trident env owns timm==0.9.16 and the UNI2-h weights cache.
# Must be created separately (see docs/DEPLOYMENT.md and environment-trident.yml).
TRIDENT_ENV = "sirocco-trident"
# Repo-root-relative path to the Trident clone.
TRIDENT_CLONE = "external/trident"
# Mapping cfg.features.model → Trident --patch_encoder flag.
ENCODER_MAP = {
    "uni2h": "uni_v2",
    "uni_v2": "uni_v2",
    "uni": "uni_v1",
    "uni_v1": "uni_v1",
    "conch": "conch_v15",
    "virchow2": "virchow2",
}


def mag_from_mpp(target_mpp: float) -> int:
    """Convert target MPP to Trident --mag integer (10x ~ 1.0 MPP)."""
    if target_mpp <= 0:
        raise ValueError(f"target_mpp must be positive, got {target_mpp}")
    return int(round(10 / target_mpp))


def trident_commit_sha(clone_dir: Path) -> str:
    """HEAD SHA of the Trident clone, or a sentinel on failure."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=clone_dir, text=True,
        ).strip()
    except Exception as e:
        return f"unknown ({type(e).__name__}: {e})"


def _resolve_slide_paths(
    cfg, wsi_dir: Path, limit: int | None,
) -> list[Path]:
    """Return the SVS paths to process.

    Priority: slide_allowlist (config) > --limit (CLI) > None (Trident scans wsi_dir).
    """
    allowlist_path = cfg.preprocessing.get("slide_allowlist", None)
    if allowlist_path:
        allow_df = pd.read_csv(allowlist_path, sep="\t")
        if "filename" not in allow_df.columns:
            raise ValueError(
                f"slide_allowlist {allowlist_path} must contain a 'filename' "
                f"column (GDC manifest TSV format)."
            )
        allowed = set(allow_df["filename"].dropna().astype(str))
        all_svs = sorted(wsi_dir.rglob("*.svs"))
        selected = [p for p in all_svs if p.name in allowed]
        if not selected:
            raise ValueError(
                f"slide_allowlist {allowlist_path} yields zero intersection "
                f"with {wsi_dir}."
            )
        logger.info(
            "slide_allowlist: %d slides selected from %d in wsi_dir (allowlist: %s)",
            len(selected), len(all_svs), allowlist_path,
        )
        return selected
    if limit is not None:
        # TODO: --limit uses alphabetical order, which ignores the TSS x GEC
        # stratification produced by sample_smoke_manifest.py. Prefer
        # slide_allowlist for smoke and CI workflows. Tracked as B16 in
        # docs/TECH_DEBT.md.
        svs_files = sorted(wsi_dir.rglob("*.svs"), key=lambda p: p.name)
        if len(svs_files) < limit:
            raise ValueError(
                f"--limit {limit} requested but only {len(svs_files)} SVS "
                f"found under {wsi_dir}"
            )
        selected = svs_files[:limit]
        logger.info(
            "--limit %d: %d alphabetical slides selected", limit, len(selected),
        )
        return selected
    return []  # empty sentinel; run_trident lets Trident scan wsi_dir itself.


def _write_trident_csv(selected: list[Path], wsi_dir: Path) -> Path:
    """Write a temp CSV (column 'wsi') from a resolved SVS path list."""
    fd, csv_path_str = tempfile.mkstemp(
        prefix=f"trident_selection_{int(time.time())}_", suffix=".csv"
    )
    csv_path = Path(csv_path_str)
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["wsi"])
        for svs in selected:
            writer.writerow([str(svs.relative_to(wsi_dir))])
    os.close(fd)
    return csv_path


def run_trident(cfg, limit: int | None = None) -> Path:
    """Invoke Trident via conda run; return the per-encoder features dir."""
    repo_root = Path(__file__).resolve().parent.parent
    trident_clone = repo_root / TRIDENT_CLONE
    entry = trident_clone / "run_batch_of_slides.py"
    if not entry.exists():
        raise FileNotFoundError(
            f"Trident clone missing at {trident_clone}. "
            f"See docs/DEPLOYMENT.md for setup."
        )

    trident_job_dir = Path(cfg.paths.root) / "trident_output"
    trident_job_dir.mkdir(parents=True, exist_ok=True)

    encoder = ENCODER_MAP.get(cfg.features.model, cfg.features.model)
    mag = mag_from_mpp(cfg.preprocessing.target_mpp)
    tile_px = cfg.preprocessing.tile_size_px
    wsi_dir = Path(cfg.paths.wsi_dir)

    cmd = [
        "conda", "run", "-n", TRIDENT_ENV, "--no-capture-output",
        "python", str(entry),
        "--task", "all",
        "--wsi_dir", str(wsi_dir),
        "--job_dir", str(trident_job_dir),
        "--mag", str(mag),
        "--patch_size", str(tile_px),
        "--overlap", "0",
        "--patch_encoder", encoder,
        "--search_nested",
    ]
    selected = _resolve_slide_paths(cfg, wsi_dir, limit)
    if selected:
        csv_path = _write_trident_csv(selected, wsi_dir)
        cmd.extend(["--custom_list_of_wsis", str(csv_path)])
        for svs in selected:
            logger.info("  selected: %s", svs.name)
    else:
        logger.info(
            "Trident wrapper: no allowlist/limit, scanning full %s", wsi_dir,
        )
    logger.info("Running Trident: %s", " ".join(cmd))
    t0 = time.time()
    subprocess.run(cmd, check=True)
    elapsed = time.time() - t0

    # Trident writes features under
    #   {job_dir}/{mag_float}x_{tile_px}px_0px_overlap/features_{encoder}/
    # Construct the expected path first, fall back to glob if naming shifts.
    expected = trident_job_dir / f"{float(mag)}x_{tile_px}px_0px_overlap" / f"features_{encoder}"
    if expected.is_dir():
        features_dir = expected
    else:
        candidates = list(trident_job_dir.glob(f"*/features_{encoder}"))
        if not candidates:
            raise RuntimeError(
                f"No features_{encoder} dir found under {trident_job_dir}"
            )
        if len(candidates) > 1:
            logger.warning(
                "Multiple features subdirs under %s: %s; using %s",
                trident_job_dir, candidates, candidates[-1],
            )
        features_dir = candidates[-1]
    logger.info("Trident wall time: %.1fs; features dir: %s", elapsed, features_dir)
    return features_dir


def link_features(features_dir: Path, cfg_features_path: Path) -> None:
    """Point cfg.paths.features at Trident's features_{encoder} subdir."""
    cfg_features_path = Path(cfg_features_path)
    if cfg_features_path.is_symlink():
        cfg_features_path.unlink()
    elif cfg_features_path.is_dir():
        # Refuse to nuke a non-empty directory; user must clean up legacy output.
        contents = list(cfg_features_path.iterdir())
        if contents:
            raise RuntimeError(
                f"{cfg_features_path} is a non-empty directory, not a symlink. "
                f"Remove it manually if it holds stale features."
            )
        cfg_features_path.rmdir()
    elif cfg_features_path.exists():
        cfg_features_path.unlink()
    cfg_features_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_features_path.symlink_to(features_dir)
    logger.info("Linked %s -> %s", cfg_features_path, features_dir)


def write_qc(cfg, features_dir: Path) -> dict:
    repo_root = Path(__file__).resolve().parent.parent
    trident_clone = repo_root / TRIDENT_CLONE
    feat_files = sorted(features_dir.glob("*.h5"))
    total_size = sum(f.stat().st_size for f in feat_files)
    encoder = ENCODER_MAP.get(cfg.features.model, cfg.features.model)
    metrics = {
        "trident_sha": trident_commit_sha(trident_clone),
        "trident_env": TRIDENT_ENV,
        "patch_encoder": encoder,
        "target_mpp": float(cfg.preprocessing.target_mpp),
        "mag": mag_from_mpp(cfg.preprocessing.target_mpp),
        "tile_size_px": int(cfg.preprocessing.tile_size_px),
        "n_features_files": len(feat_files),
        "features_dir": str(features_dir),
        "features_total_bytes": int(total_size),
    }
    qc_dir = Path(cfg.paths.logs)
    qc_dir.mkdir(parents=True, exist_ok=True)
    qc_path = qc_dir / "trident_qc.json"
    qc_path.write_text(json.dumps(metrics, indent=2, default=str))
    logger.info("QC written to %s", qc_path)
    logger.info("QC: %s", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N SVS (alphabetical by filename). "
             "Useful for smoke runs. No limit if omitted.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = OmegaConf.load(args.config)
    if args.override:
        cfg.merge_with_dotlist(args.override)
    OmegaConf.resolve(cfg)

    features_dir = run_trident(cfg, limit=args.limit)
    link_features(features_dir, Path(cfg.paths.features))
    write_qc(cfg, features_dir)


if __name__ == "__main__":
    main()

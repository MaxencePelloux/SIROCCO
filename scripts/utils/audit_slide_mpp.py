"""
scripts/utils/audit_slide_mpp.py

One-shot audit of MPP metadata availability across a WSI directory.

Trident (and any pipeline that honors a target_mpp) refuses to process slides
whose OpenSlide metadata does not expose an MPP value — the resolution
conversion is not well-defined without it. Some TCGA slides ship without
MPP (typically degenerate tiny artifacts); excluding them upstream is the
only safe path.

Usage:
    python scripts/utils/audit_slide_mpp.py \
        --wsi_dir /export/home/scratch/pellouxp/gec_morphology/wsi \
        --output /u/trinhvq/.../data/gec_morphology/audit_mpp_report.csv

Output:
    CSV with one row per SVS, columns:
        slide_id, filename, size_mb, dims_level0_x, dims_level0_y,
        n_levels, mpp_aperio, mpp_openslide_x, has_valid_mpp, mpp_effective

    Plus a stdout summary:
        - Total / valid / invalid counts.
        - Listing of slides without MPP.
        - MPP value distribution (min/median/max).
        - Size distribution of the slides missing MPP.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _safe_float(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def audit_slide(svs_path: Path) -> dict:
    """Open one SVS with openslide and extract MPP + dimension metadata."""
    import openslide
    row = {
        "slide_id": svs_path.stem.split(".")[0],
        "filename": svs_path.name,
        "size_mb": round(svs_path.stat().st_size / 1e6, 2),
        "dims_level0_x": None,
        "dims_level0_y": None,
        "n_levels": None,
        "mpp_aperio": None,
        "mpp_openslide_x": None,
        "has_valid_mpp": False,
        "mpp_effective": None,
        "error": None,
    }
    try:
        slide = openslide.OpenSlide(str(svs_path))
    except Exception as e:
        row["error"] = f"open_failed: {type(e).__name__}: {e}"
        return row
    try:
        row["dims_level0_x"] = int(slide.dimensions[0])
        row["dims_level0_y"] = int(slide.dimensions[1])
        row["n_levels"] = int(slide.level_count)
        row["mpp_aperio"] = _safe_float(slide.properties.get("aperio.MPP"))
        row["mpp_openslide_x"] = _safe_float(slide.properties.get("openslide.mpp-x"))
        effective = row["mpp_aperio"] or row["mpp_openslide_x"]
        row["mpp_effective"] = effective
        row["has_valid_mpp"] = effective is not None and effective > 0
    finally:
        slide.close()
    return row


def audit_dir(wsi_dir: Path) -> pd.DataFrame:
    svs_files = sorted(wsi_dir.rglob("*.svs"))
    logger.info("Auditing %d SVS files under %s", len(svs_files), wsi_dir)
    rows = [audit_slide(p) for p in svs_files]
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> None:
    n_total = len(df)
    n_valid = int(df["has_valid_mpp"].sum())
    n_invalid = n_total - n_valid
    print("=" * 60)
    print(f"MPP audit summary")
    print("=" * 60)
    print(f"Total SVS scanned        : {n_total}")
    print(f"With valid MPP           : {n_valid}")
    print(f"Without valid MPP        : {n_invalid}")
    if n_invalid > 0:
        print()
        print(f"--- Slides missing MPP ({n_invalid}) ---")
        missing = df[~df["has_valid_mpp"]][
            ["slide_id", "filename", "size_mb", "n_levels", "error"]
        ].sort_values("size_mb")
        for _, r in missing.iterrows():
            err = f" | error={r['error']}" if r["error"] else ""
            print(
                f"  {r['slide_id']:30s}  {r['size_mb']:>8.2f} MB  "
                f"levels={r['n_levels']}{err}"
            )
        print()
        print("--- Size distribution of missing-MPP slides (MB) ---")
        sizes = missing["size_mb"].to_numpy()
        if len(sizes) > 0:
            print(
                f"  min={sizes.min():.2f}  median={np.median(sizes):.2f}  "
                f"max={sizes.max():.2f}"
            )
    if n_valid > 0:
        print()
        print("--- MPP distribution (valid slides) ---")
        mpps = df[df["has_valid_mpp"]]["mpp_effective"].to_numpy()
        print(
            f"  min={mpps.min():.4f}  median={np.median(mpps):.4f}  "
            f"max={mpps.max():.4f}  unique={sorted(set(round(float(x), 4) for x in mpps))}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wsi_dir", type=Path, required=True,
                        help="Directory containing SVS files (recursive scan).")
    parser.add_argument("--output", type=Path, required=True,
                        help="Path for the CSV audit report.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if not args.wsi_dir.is_dir():
        print(f"ERROR: wsi_dir not a directory: {args.wsi_dir}", file=sys.stderr)
        sys.exit(1)

    df = audit_dir(args.wsi_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    logger.info("Wrote audit report to %s (%d rows)", args.output, len(df))
    summarize(df)


if __name__ == "__main__":
    main()

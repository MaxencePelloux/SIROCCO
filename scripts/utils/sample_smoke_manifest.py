"""
scripts/utils/sample_smoke_manifest.py

Pick a 10-slide stratified subset of a full GDC manifest for the smoke run.

Inputs:
    --gdc-manifest  path to the full GDC manifest TSV
                    (id, filename, md5, size, state).
    --labels        path to labels.parquet produced by scripts/01_derive_labels.py.

Constraints on the subset:
    - Only DX tumor slides (slide_type == 'DX' and sample_type == 'tumor',
      parsed from the TCGA barcode in filename).
    - Only slides whose patient_id appears in labels.parquet.
    - At least min_per_class patients per gec_positive class.
    - At least min_tss distinct tissue_source_site values, so downstream
      batch-correction audit has something to look at.
    - Deterministic given --seed.

Output:
    TSV (same schema as the input GDC manifest) written next to the input
    as gdc_manifest_smoke.txt, unless --output is given.
"""
from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TCGA_BARCODE_RE = re.compile(
    r"^(?P<patient>TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})"
    r"-(?P<sample>\d{2}[A-Z])"
    r"-(?P<portion>\d{2})"
    r"-(?P<slide_type>DX|TS|BS|MS)(?P<slide_num>\d+)"
)


def parse_filename(name: str) -> dict | None:
    """Return TCGA metadata dict for a GDC filename, or None if unparseable."""
    stem = name.split(".")[0]
    m = TCGA_BARCODE_RE.match(stem)
    if not m:
        return None
    gd = m.groupdict()
    sample_code = int(gd["sample"][:2])
    sample_type = (
        "tumor" if sample_code < 10
        else "normal" if sample_code < 20
        else "control"
    )
    return {
        "slide_id": stem,
        "patient_id": gd["patient"],
        "slide_type": gd["slide_type"],
        "sample_type": sample_type,
        "tissue_source_site": gd["patient"][5:7],
    }


def sample_smoke(
    gdc: pd.DataFrame, labels: pd.DataFrame,
    n_total: int = 10, min_per_class: int = 3, min_tss: int = 4, seed: int = 42,
) -> pd.DataFrame:
    """Return the subset of `gdc` satisfying the smoke constraints."""
    rng = np.random.default_rng(seed)

    parsed_rows = []
    for idx, row in gdc.iterrows():
        info = parse_filename(row["filename"])
        if info is None or info["slide_type"] != "DX" or info["sample_type"] != "tumor":
            continue
        info["_gdc_idx"] = idx
        parsed_rows.append(info)
    if not parsed_rows:
        raise ValueError("No DX tumor slides in the GDC manifest")

    parsed = pd.DataFrame(parsed_rows)
    labeled = labels.set_index("patient_id")["gec_positive"]
    parsed = parsed[parsed["patient_id"].isin(labeled.index)].copy()
    parsed["gec_positive"] = parsed["patient_id"].map(labeled).astype(bool)

    n_pos_avail = int(parsed["gec_positive"].sum())
    n_neg_avail = int((~parsed["gec_positive"]).sum())
    if n_pos_avail < min_per_class or n_neg_avail < min_per_class:
        raise ValueError(
            f"Insufficient class balance in labeled DX tumor slides: "
            f"{n_pos_avail} GEC+, {n_neg_avail} GEC-"
        )

    # Rank TSS by how many both-class members they have.
    tss_both = parsed.groupby("tissue_source_site").apply(
        lambda g: g["gec_positive"].any() and (~g["gec_positive"]).any()
    )
    preferred_tss = tss_both[tss_both].index.tolist()
    other_tss = [t for t in parsed["tissue_source_site"].unique() if t not in preferred_tss]
    rng.shuffle(preferred_tss)
    rng.shuffle(other_tss)
    tss_order = preferred_tss + other_tss
    if len(tss_order) < min_tss:
        raise ValueError(
            f"Only {len(tss_order)} distinct TSS available; need {min_tss}"
        )

    picked_idx: list[int] = []
    picked_pos = picked_neg = 0
    used_slide_ids: set[str] = set()

    # First pass: one slide per TSS (alternating class preference).
    for i, tss in enumerate(tss_order[:min_tss]):
        want_pos = (i % 2 == 0)
        pool = parsed[(parsed["tissue_source_site"] == tss)
                      & (parsed["gec_positive"] == want_pos)
                      & (~parsed["slide_id"].isin(used_slide_ids))]
        if len(pool) == 0:
            pool = parsed[(parsed["tissue_source_site"] == tss)
                          & (~parsed["slide_id"].isin(used_slide_ids))]
        if len(pool) == 0:
            continue
        row = pool.sample(1, random_state=int(rng.integers(0, 2**31))).iloc[0]
        picked_idx.append(row["_gdc_idx"])
        used_slide_ids.add(row["slide_id"])
        picked_pos += int(row["gec_positive"])
        picked_neg += int(not row["gec_positive"])

    # Second pass: fill to n_total with class balance.
    remaining = parsed[~parsed["slide_id"].isin(used_slide_ids)].copy()
    while len(picked_idx) < n_total and len(remaining) > 0:
        if picked_pos < min_per_class:
            pool = remaining[remaining["gec_positive"]]
        elif picked_neg < min_per_class:
            pool = remaining[~remaining["gec_positive"]]
        else:
            pool = remaining
        if len(pool) == 0:
            pool = remaining
        row = pool.sample(1, random_state=int(rng.integers(0, 2**31))).iloc[0]
        picked_idx.append(row["_gdc_idx"])
        used_slide_ids.add(row["slide_id"])
        picked_pos += int(row["gec_positive"])
        picked_neg += int(not row["gec_positive"])
        remaining = remaining[~remaining["slide_id"].isin(used_slide_ids)]

    if len(picked_idx) < n_total:
        raise ValueError(
            f"Could only assemble {len(picked_idx)} slides (target {n_total})"
        )

    chosen = parsed[parsed["_gdc_idx"].isin(picked_idx)]
    logger.info(
        "Selected %d slides: %d GEC+, %d GEC-, %d distinct TSS (%s)",
        len(chosen),
        int(chosen["gec_positive"].sum()),
        int((~chosen["gec_positive"]).sum()),
        chosen["tissue_source_site"].nunique(),
        ",".join(sorted(chosen["tissue_source_site"].unique())),
    )
    return gdc.loc[picked_idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gdc-manifest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--n-total", type=int, default=10)
    parser.add_argument("--min-per-class", type=int, default=3)
    parser.add_argument("--min-tss", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--mpp-audit-csv", type=Path, default=None,
        help="Optional CSV produced by scripts/utils/audit_slide_mpp.py; "
             "when provided, slides with has_valid_mpp=False are dropped "
             "from the GDC manifest before stratified sampling.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    gdc = pd.read_csv(args.gdc_manifest, sep="\t")
    # Optional MPP filter. Applied BEFORE stratification so the retained
    # prevalence and TSS coverage reflect only the slides we can actually
    # process downstream.
    if args.mpp_audit_csv is not None:
        audit = pd.read_csv(args.mpp_audit_csv)
        if "has_valid_mpp" not in audit.columns or "filename" not in audit.columns:
            raise ValueError(
                f"--mpp-audit-csv {args.mpp_audit_csv} must have columns "
                f"'filename' and 'has_valid_mpp' (produced by audit_slide_mpp.py)."
            )
        valid_filenames = set(
            audit.loc[audit["has_valid_mpp"].astype(bool), "filename"]
                 .dropna().astype(str)
        )
        before = len(gdc)
        gdc = gdc[gdc["filename"].astype(str).isin(valid_filenames)].reset_index(drop=True)
        logger.info(
            "MPP filter applied: %d slides excluded before stratification "
            "(%d retained from %d total)",
            before - len(gdc), len(gdc), before,
        )

    # Accept either a labels.parquet (post-01_derive_labels) or the raw IAB TSV
    # (pre-pipeline). The TSV is one row per id_sample; aggregate to one row
    # per patient via OR on gec_score >= 1.
    if args.labels.suffix == ".tsv":
        raw = pd.read_csv(args.labels, sep="\t")
        raw["gec_positive"] = raw["gec_score"] >= 1
        labels = raw.groupby("patient_id", as_index=False)["gec_positive"].any()
    else:
        labels = pd.read_parquet(args.labels)
    subset = sample_smoke(
        gdc, labels,
        n_total=args.n_total,
        min_per_class=args.min_per_class,
        min_tss=args.min_tss,
        seed=args.seed,
    )
    out_path = args.output or args.gdc_manifest.parent / "gdc_manifest_smoke.txt"
    subset.to_csv(out_path, sep="\t", index=False)
    logger.info("Wrote %d rows to %s", len(subset), out_path)


if __name__ == "__main__":
    main()

"""
src/gec_morphology/models/dataset.py

Shared SlideFeaturesDataset used by all three aggregation models
(CLAM, 2DMamba, GAT). Loads per-slide HDF5 and returns bags of tile
embeddings.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SlideFeaturesDataset(Dataset):
    """Per-slide bag of UNI2-h tile embeddings + label.

    Returns:
        embeddings : Tensor (N_tiles, 1536)
        coords     : Tensor (N_tiles, 2)
        label      : Tensor scalar (float for binary) or (4,) for multitask
        slide_id   : str
    """

    def __init__(self, slide_ids: list[str], labels: pd.DataFrame,
                 features_dir: Path, label_col: str = "gec_positive",
                 max_tiles: int | None = None, seed: int = 42):
        self.slide_ids = list(slide_ids)
        self.labels = labels.set_index("patient_id")
        self.features_dir = Path(features_dir)
        self.label_col = label_col
        self.max_tiles = max_tiles
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.slide_ids)

    def __getitem__(self, idx):
        slide_id = self.slide_ids[idx]
        patient_id = slide_id[:12]  # TCGA convention
        path = self.features_dir / f"{slide_id}.h5"
        with h5py.File(path, "r") as f:
            # Trident writes the main tensor under "features"; legacy
            # module-03 wrote it under "embeddings". Accept either so
            # existing artifacts remain readable during migration.
            key = "features" if "features" in f else "embeddings"
            embeddings = f[key][:]
            coords = f["coords"][:]

        # Optional tile subsampling for memory-constrained training
        if self.max_tiles is not None and len(embeddings) > self.max_tiles:
            sel = self.rng.choice(len(embeddings), size=self.max_tiles, replace=False)
            embeddings = embeddings[sel]
            coords = coords[sel]

        # Label
        row = self.labels.loc[patient_id]
        if self.label_col == "gec_positive":
            label = torch.tensor(float(row["gec_positive"]), dtype=torch.float32)
        elif self.label_col == "gec_score":
            label = torch.tensor(float(row["gec_score"]) / 4.0, dtype=torch.float32)
        elif self.label_col == "multitask":
            label = torch.tensor(
                [float(row[f"{g}_on"]) for g in ["ERFE", "HOXC6", "LAMP5", "ULBP2"]],
                dtype=torch.float32,
            )
        else:
            raise ValueError(f"Unknown label_col: {self.label_col}")

        return {
            "embeddings": torch.from_numpy(embeddings).float(),
            "coords": torch.from_numpy(coords).long(),
            "label": label,
            "slide_id": slide_id,
        }


def collate_variable_bags(batch):
    """Collate function that keeps variable-length bags as a list.

    MIL models typically process one slide at a time due to wildly different
    tile counts; we use batch_size=1 in dataloader and accumulate gradients
    for effective batching.
    """
    return {
        "embeddings": [b["embeddings"] for b in batch],
        "coords": [b["coords"] for b in batch],
        "label": torch.stack([b["label"] for b in batch]),
        "slide_id": [b["slide_id"] for b in batch],
    }

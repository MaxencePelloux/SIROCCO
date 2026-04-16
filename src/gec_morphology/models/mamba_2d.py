"""
src/gec_morphology/models/mamba_2d.py

2DMambaMIL wrapper. Uses the upstream implementation from
https://github.com/AtlasAnalyticsLab/2DMamba (CVPR 2025, Trinh et al.)
when installed; otherwise falls back to 1D MambaMIL.

The 2D selective scan preserves spatial structure of tiled WSIs
(avoiding the "spatial discrepancy" of flattening into 1D).

Because tiles have (x, y) pixel coordinates rather than (row, col) grid
indices, we first bin coords into a regular grid (using target_mpp and
tile_size_px to infer the stride), then dispatch into 2DMamba.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def coords_to_grid_indices(coords: torch.Tensor, tile_size: int) -> tuple[torch.Tensor, int, int]:
    """Convert pixel (x, y) coordinates to integer grid (row, col).

    Returns (grid_indices, H, W) where grid_indices[:, 0] = row, [:, 1] = col.
    Non-tissue cells in the grid will be zero-padded during forward pass.
    """
    cols = (coords[:, 0] / tile_size).long()
    rows = (coords[:, 1] / tile_size).long()
    # Normalize to 0-based
    cols = cols - cols.min()
    rows = rows - rows.min()
    H = int(rows.max().item()) + 1
    W = int(cols.max().item()) + 1
    return torch.stack([rows, cols], dim=1), H, W


class Mamba2DAggregator(nn.Module):
    """2DMambaMIL-style aggregator with a feed-forward fallback.

    The actual 2DMamba block is complex (custom CUDA kernels); when the
    upstream package isn't importable, we swap in a lightweight bidirectional
    1D Mamba to keep the pipeline runnable.
    """

    def __init__(self, in_dim: int = 1536, hidden_dim: int = 512,
                 n_outputs: int = 1, n_layers: int = 2, tile_size: int = 256):
        super().__init__()
        self.tile_size = tile_size
        self.proj = nn.Linear(in_dim, hidden_dim)

        try:
            from mamba_2d import Mamba2DBlock  # upstream package, if installed
            self.backbone = nn.Sequential(*[
                Mamba2DBlock(hidden_dim) for _ in range(n_layers)
            ])
            self.backbone_type = "2d"
        except ImportError:
            # Fallback: bidirectional Mamba1D (from mamba-ssm package)
            try:
                from mamba_ssm import Mamba
                self.backbone = nn.ModuleList([Mamba(d_model=hidden_dim) for _ in range(n_layers)])
                self.backbone_type = "1d_fallback"
            except ImportError:
                # Pure-torch fallback: transformer encoder
                layer = nn.TransformerEncoderLayer(
                    d_model=hidden_dim, nhead=8, batch_first=True,
                )
                self.backbone = nn.TransformerEncoder(layer, num_layers=n_layers)
                self.backbone_type = "transformer_fallback"

        self.attention_pool = nn.Sequential(
            nn.Linear(hidden_dim, 1),
        )
        self.classifier = nn.Linear(hidden_dim, n_outputs)

    def forward(self, embeddings: torch.Tensor, coords: torch.Tensor) -> dict:
        """embeddings: (N, D), coords: (N, 2) — pixel coords."""
        h = self.proj(embeddings)  # (N, H)

        if self.backbone_type == "2d":
            grid_idx, H, W = coords_to_grid_indices(coords, self.tile_size)
            feat_map = torch.zeros(1, H, W, h.shape[1], device=h.device)
            mask = torch.zeros(1, H, W, device=h.device, dtype=torch.bool)
            feat_map[0, grid_idx[:, 0], grid_idx[:, 1]] = h
            mask[0, grid_idx[:, 0], grid_idx[:, 1]] = True
            h_grid = self.backbone(feat_map, mask)  # (1, H, W, D)
            h = h_grid[0][mask[0]]  # back to (N, D)
        elif self.backbone_type == "1d_fallback":
            h = h.unsqueeze(0)  # (1, N, D)
            for layer in self.backbone:
                h = h + layer(h)
            h = h.squeeze(0)
        else:  # transformer fallback
            h = self.backbone(h.unsqueeze(0)).squeeze(0)

        # Attention pooling
        attn_logits = self.attention_pool(h).squeeze(-1)
        attn = torch.softmax(attn_logits, dim=0)
        pooled = (attn.unsqueeze(-1) * h).sum(dim=0)

        logits = self.classifier(pooled)
        return {"logits": logits, "attention": attn, "slide_repr": pooled,
                "backbone_type": self.backbone_type}

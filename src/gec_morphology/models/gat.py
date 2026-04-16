"""
src/gec_morphology/models/gat.py

C3PRO-inspired Graph Attention Network aggregator. Tiles are nodes; edges
connect spatially adjacent tiles (8-neighborhood on the tile grid).

Rationale: the GEC signature likely reflects tumor microenvironment
interactions (EMT, immune infiltrate, stromal reaction) — all of which
involve neighboring tile contexts. Graph attention captures this
inductive bias.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_spatial_edges(coords: torch.Tensor, tile_size: int,
                       radius: float = 1.5) -> torch.Tensor:
    """Build edge_index (2, E) connecting each tile to its 8-neighbors.

    Uses chebyshev distance on the tile grid: two tiles are connected if
    |dx|/tile_size <= 1 and |dy|/tile_size <= 1, excluding self-loops.
    radius=1.5 conservatively includes diagonals.
    """
    N = coords.size(0)
    # Compute pairwise differences in tile units
    xy = coords.float() / tile_size  # (N, 2)
    diff = xy.unsqueeze(1) - xy.unsqueeze(0)  # (N, N, 2)
    dist = diff.abs().max(dim=-1).values  # chebyshev distance
    neighbors = (dist > 0) & (dist <= radius)
    src, dst = neighbors.nonzero(as_tuple=True)
    return torch.stack([src, dst], dim=0)


class GATLayer(nn.Module):
    """Single-head GAT (Veličković et al., 2018)."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Linear(2 * out_dim, 1, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """x: (N, D_in), edge_index: (2, E). Returns (N, D_out)."""
        h = self.W(x)  # (N, D_out)
        src, dst = edge_index
        e_in = torch.cat([h[src], h[dst]], dim=-1)       # (E, 2*D)
        alpha = F.leaky_relu(self.a(e_in).squeeze(-1), negative_slope=0.2)
        # Softmax over incoming edges per destination node
        alpha = scatter_softmax(alpha, dst, num_nodes=h.size(0))
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        # Aggregate
        out = torch.zeros_like(h)
        out.index_add_(0, dst, alpha.unsqueeze(-1) * h[src])
        return out


def scatter_softmax(src: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Numerically stable softmax over groups defined by `index`."""
    # Max per group for stability
    max_per_node = torch.full((num_nodes,), float("-inf"), device=src.device)
    max_per_node.scatter_reduce_(0, index, src, reduce="amax", include_self=True)
    src_stable = src - max_per_node[index]
    exp = src_stable.exp()
    sum_per_node = torch.zeros(num_nodes, device=src.device)
    sum_per_node.index_add_(0, index, exp)
    return exp / (sum_per_node[index] + 1e-12)


class GATAggregator(nn.Module):
    def __init__(self, in_dim: int = 1536, hidden_dim: int = 512,
                 n_outputs: int = 1, n_layers: int = 2, tile_size: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.tile_size = tile_size
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([
            GATLayer(hidden_dim, hidden_dim, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.attention_pool = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Linear(hidden_dim, n_outputs)

    def forward(self, embeddings: torch.Tensor, coords: torch.Tensor) -> dict:
        edge_index = build_spatial_edges(coords, self.tile_size).to(embeddings.device)
        h = self.proj(embeddings)
        for layer in self.layers:
            h = F.elu(layer(h, edge_index)) + h  # residual

        attn_logits = self.attention_pool(h).squeeze(-1)
        attn = torch.softmax(attn_logits, dim=0)
        pooled = (attn.unsqueeze(-1) * h).sum(dim=0)

        logits = self.classifier(pooled)
        return {"logits": logits, "attention": attn, "slide_repr": pooled,
                "n_edges": edge_index.size(1)}

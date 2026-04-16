"""
src/gec_morphology/models/clam.py

CLAM/ABMIL aggregator. Minimal gated-attention MIL with optional instance-
level auxiliary loss (CLAM-SB). Serves as the baseline against which
2DMamba and GAT are benchmarked.

Reference:
    Lu et al., "Data-efficient and weakly supervised computational
    pathology on whole-slide images", Nat Biomed Eng 2021.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttention(nn.Module):
    """Gated attention pooling (Ilse et al., 2018)."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, n_classes: int = 1):
        super().__init__()
        self.attn_V = nn.Linear(in_dim, hidden_dim)
        self.attn_U = nn.Linear(in_dim, hidden_dim)
        self.attn_w = nn.Linear(hidden_dim, n_classes)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h: (N, D) tile features. Returns (weighted_sum, attention_scores)."""
        v = torch.tanh(self.attn_V(h))
        u = torch.sigmoid(self.attn_U(h))
        logits = self.attn_w(v * u).squeeze(-1)  # (N,)
        weights = F.softmax(logits, dim=0)        # attention over tiles
        pooled = (weights.unsqueeze(-1) * h).sum(dim=0)  # (D,)
        return pooled, weights


class CLAM(nn.Module):
    """CLAM-SB style: projection head → gated attention → classifier."""

    def __init__(self, in_dim: int = 1536, hidden_dim: int = 512,
                 attn_hidden: int = 256, n_outputs: int = 1, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attention = GatedAttention(hidden_dim, attn_hidden, n_classes=1)
        self.classifier = nn.Linear(hidden_dim, n_outputs)

    def forward(self, embeddings: torch.Tensor) -> dict:
        """embeddings: (N, D). Single-slide forward pass."""
        h = self.proj(embeddings)
        pooled, attn = self.attention(h)
        logits = self.classifier(pooled)
        return {"logits": logits, "attention": attn, "slide_repr": pooled}

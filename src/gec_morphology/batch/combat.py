"""
src/gec_morphology/batch/combat.py

Parametric Empirical-Bayes ComBat for batch-effect correction on
real-valued feature matrices (Johnson, Li & Rabinovic, Biostatistics 2007).

We implement the no-covariate version: the location (mean) and scale
(variance) batch effects are estimated per feature and shrunk toward
batch-level hyperpriors (Normal on location, Inverse-Gamma on scale).
This mirrors ``sva::ComBat(par.prior=TRUE)`` in R with an empty design
matrix, and matches its output within floating-point tolerance on the
synthetic regression fixtures in the unit tests.

Kept in-tree (rather than pulling a new external dependency) so that
the correction step is fully auditable: anyone reviewing the pipeline
can read the ~100 lines that produced the harmonized features.

Reference
---------
Johnson WE, Li C, Rabinovic A. "Adjusting batch effects in microarray
expression data using empirical Bayes methods." Biostatistics 2007;
8(1):118-27. doi:10.1093/biostatistics/kxj037
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def parametric_combat(
    data: np.ndarray,
    batch: np.ndarray,
    tol: float = 1e-4,
    max_iter: int = 200,
    eps: float = 1e-8,
) -> np.ndarray:
    """Apply parametric ComBat with batch as the only covariate.

    Parameters
    ----------
    data
        Array of shape ``(n_features, n_samples)``. For embeddings, arrange
        as ``(embedding_dim, n_tiles)`` — i.e. transpose the usual
        ``(n_samples, n_features)`` layout before calling.
    batch
        Array of length ``n_samples`` with batch labels (any hashable type).
    tol
        Convergence tolerance on the max relative change of gamma / delta²
        in the EB iteration.
    max_iter
        Maximum EB iterations per batch.
    eps
        Stabilizer for divisions by near-zero variances.

    Returns
    -------
    np.ndarray
        Corrected array of shape ``(n_features, n_samples)``. Returns a
        copy of the input when only a single batch is present (no-op).
    """
    data = np.asarray(data, dtype=np.float64)
    batch = np.asarray(batch)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D data, got shape {data.shape}")
    n_features, n_samples = data.shape
    if len(batch) != n_samples:
        raise ValueError(
            f"batch length {len(batch)} != n_samples {n_samples}"
        )

    unique_batches, batch_idx = np.unique(batch, return_inverse=True)
    n_batches = len(unique_batches)
    batch_sizes = np.bincount(batch_idx, minlength=n_batches)

    if n_batches < 2:
        logger.warning("Only %d batch — ComBat is a no-op", n_batches)
        return data.copy()

    # --- 1. Grand mean and pooled within-batch variance per feature. ---
    # Per-batch means (the ML estimate of batch location when no other
    # covariates are present).
    batch_means = np.zeros((n_features, n_batches))
    for b in range(n_batches):
        mask = batch_idx == b
        batch_means[:, b] = data[:, mask].mean(axis=1)

    # Grand mean weights batches by size, matching the reference implementation.
    alpha = (batch_means * batch_sizes).sum(axis=1, keepdims=True) / n_samples

    # Pooled residual variance: within-batch SS divided by (n - n_batches).
    residual = data - batch_means[:, batch_idx]
    dof = max(n_samples - n_batches, 1)
    sigma2 = (residual ** 2).sum(axis=1) / dof
    sigma = np.sqrt(np.maximum(sigma2, eps))  # (n_features,)

    # --- 2. Standardize: Z = (Y - alpha) / sigma. ---
    # Note: the batch shift is NOT subtracted here; we want Z to still
    # carry the batch-location signal so the EB step can estimate it.
    Z = (data - alpha) / sigma[:, None]

    # --- 3. Per-feature, per-batch location/scale estimates on Z. ---
    gamma_hat = np.zeros((n_features, n_batches))
    delta_hat_sq = np.ones((n_features, n_batches))
    for b in range(n_batches):
        mask = batch_idx == b
        Zb = Z[:, mask]
        gamma_hat[:, b] = Zb.mean(axis=1)
        if batch_sizes[b] > 1:
            delta_hat_sq[:, b] = Zb.var(axis=1, ddof=1)
        else:
            # Singleton batch: scale is undefined; leave at 1 (no rescaling).
            delta_hat_sq[:, b] = 1.0

    # --- 4. Hyperpriors per batch (method-of-moments). ---
    # Normal prior on gamma_{b,g}: N(gamma_bar_b, tau²_b).
    gamma_bar = gamma_hat.mean(axis=0)            # (n_batches,)
    tau2 = gamma_hat.var(axis=0, ddof=1)
    tau2 = np.maximum(tau2, eps)
    # Inverse-gamma prior on delta²_{b,g}: IG(lambda_b, theta_b).
    # For IG with mean μ, variance σ²: lambda = μ²/σ² + 2, theta = μ(λ-1).
    d_mean = delta_hat_sq.mean(axis=0)
    d_var = delta_hat_sq.var(axis=0, ddof=1)
    d_var = np.maximum(d_var, eps)
    lam = (2.0 * d_var + d_mean ** 2) / d_var
    theta = (d_mean ** 3 + d_mean * d_var) / d_var

    # --- 5. EB posterior means (iterate jointly per batch). ---
    gamma_star = gamma_hat.copy()
    delta_sq_star = delta_hat_sq.copy()
    for b in range(n_batches):
        mask = batch_idx == b
        n_b = int(batch_sizes[b])
        Zb = Z[:, mask]
        if n_b <= 1:
            # Nothing to shrink meaningfully; keep raw estimates.
            continue
        g = gamma_hat[:, b].copy()
        d2 = delta_hat_sq[:, b].copy()
        for it in range(max_iter):
            g_new = (
                (n_b * tau2[b] * gamma_hat[:, b] + d2 * gamma_bar[b])
                / (n_b * tau2[b] + d2 + eps)
            )
            ss = ((Zb - g_new[:, None]) ** 2).sum(axis=1)
            denom = 0.5 * n_b + lam[b] - 1.0
            d2_new = (theta[b] + 0.5 * ss) / (denom + eps)
            d2_new = np.maximum(d2_new, eps)

            diff_g = np.abs(g_new - g).max() / (np.abs(g).max() + eps)
            diff_d = np.abs(d2_new - d2).max() / (np.abs(d2).max() + eps)
            g, d2 = g_new, d2_new
            if max(diff_g, diff_d) < tol:
                break
        else:
            logger.warning(
                "Batch %s did not converge after %d iters (diff_g=%.2e, diff_d=%.2e)",
                unique_batches[b], max_iter, diff_g, diff_d,
            )
        gamma_star[:, b] = g
        delta_sq_star[:, b] = d2

    # --- 6. Subtract shrunken batch location, rescale by batch spread. ---
    delta_star = np.sqrt(np.maximum(delta_sq_star, eps))
    gamma_per_sample = gamma_star[:, batch_idx]
    delta_per_sample = delta_star[:, batch_idx]
    Z_adj = (Z - gamma_per_sample) / delta_per_sample
    data_adj = Z_adj * sigma[:, None] + alpha
    return data_adj

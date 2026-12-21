#!/usr/bin/env python
"""
One repetition: build one random circuit, simulate its recording sessions, and score every estimator.

Every experiment runner calls one_repetition once per circuit.
"""

import sys
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.core import (
    get_nonlinearity,
    create_multinetwork_dataset,
    estimate_connectivity_weights,
    per_session_var_estimate,
    per_session_ridge_glm_estimate,
    projected_gradient_causal,
    calculate_spectral_radius,
    adjust_spectral_radius,
)


# ============================================================================
# The core computation: one repetition
# ============================================================================

def one_repetition(rep_idx, seed, num_sessions, max_timesteps, num_nodes,
                   num_cpgs, num_measured, num_stimulated, stim_gain,
                   nonlinearity_name, non_negative_weights=True,
                   force_stable=True, fixed_stim=False, obs_noise_std=0.0,
                   return_matrices=False, dataset_hook=None):
    """
    Run one repetition: generate a random topology, simulate K sessions,
    estimate connectivity, evaluate against ground truth.

    This is THE canonical implementation. Both run_experiments.py and
    run_single_rep.py call this function.

    Args:
        return_matrices: If True, also return (distances, matrices) tuple
                        where matrices contains true_W, approx_W, optim_W, etc.
                        If False, return distances dict only.
        dataset_hook: Optional callable applied in-place to the simulated
                        dataset before estimation, used to inject observation-
                        side corruptions (E9 session mis-registration). It must
                        not touch ground-truth W. None = no corruption.
    """
    torch.manual_seed(seed + rep_idx)
    np.random.seed(seed + rep_idx)

    phi = get_nonlinearity(nonlinearity_name)

    # Simulate K=num_sessions sessions with shared topology
    dataset = create_multinetwork_dataset(
        num_sessions, max_timesteps, num_nodes, num_cpgs,
        num_measured, num_stimulated, fixed_stim, stim_gain,
        phi, non_negative_weights, force_stable, obs_noise_std,
    )
    if dataset_hook is not None:
        dataset_hook(dataset)

    # Estimate connectivity (non-negativity prior applied uniformly to all estimates)
    estim = estimate_connectivity_weights(num_nodes, dataset, non_negative_weights)
    true_W = estim["true_W"]
    approx_W = estim["approx_W"]
    Adj = estim["Adj"]
    cov_x = estim["cov_x"]
    cov_dtx = estim["cov_dtx"]

    # Granger refinement
    _, optim_W = projected_gradient_causal(
        cov_x, cov_dtx, non_negative_weights=non_negative_weights,
    )

    # Per-session VAR baseline (OLS, invert-then-accumulate)
    var_W = per_session_var_estimate(num_nodes, dataset, non_negative_weights)

    # Per-neuron Ridge-GLM baseline (L2 regularization, per-session, then averaged)
    # Note: alpha=0 gives OLS = VAR row-by-row; Ridge adds bias toward zero
    glm_W = per_session_ridge_glm_estimate(num_nodes, dataset, alpha=1.0,
                                           non_negative_weights=non_negative_weights)

    # Baselines
    eps = np.finfo(float).eps
    if non_negative_weights:
        sample_W = eps + np.random.rand(*true_W.shape)
    else:
        sample_W = 2 * (eps + np.random.rand(*true_W.shape) - 0.5)
    adj_sample_W = Adj * sample_W
    spec_adj_sample_W = adjust_spectral_radius(
        adj_sample_W, target_radius=calculate_spectral_radius(true_W)
    )
    oracle_W = estim["oracle_W"]

    # Correlation baseline
    diag_x = np.sqrt(np.diag(cov_x))
    diag_x[diag_x < 1e-10] = 1e-10
    corr_W = cov_dtx / np.outer(diag_x, diag_x)
    sr_corr = calculate_spectral_radius(corr_W)
    if sr_corr > 0:
        corr_W = corr_W / sr_corr

    # Distances (normalized by N, cast to float for JSON serialization)
    distances = {
        "chance_distance": float(np.linalg.norm(true_W - sample_W, "fro") / num_nodes),
        "adjacency_distance": float(np.linalg.norm(true_W - adj_sample_W, "fro") / num_nodes),
        "spectral_distance": float(np.linalg.norm(true_W - spec_adj_sample_W, "fro") / num_nodes),
        "correlation_distance": float(np.linalg.norm(true_W - corr_W, "fro") / num_nodes),
        "oracle_distance": float(np.linalg.norm(true_W - oracle_W, "fro") / num_nodes),
        "var_distance": float(np.linalg.norm(true_W - var_W, "fro") / num_nodes),
        "glm_distance": float(np.linalg.norm(true_W - glm_W, "fro") / num_nodes),
        "estimate_distance": float(np.linalg.norm(true_W - approx_W, "fro") / num_nodes),
        "optimized_distance": float(np.linalg.norm(true_W - optim_W, "fro") / num_nodes),
        # Diagnostics for sampling sufficiency analysis
        "condition_number": float(estim["condition_number"]),
        "model_mismatch_norm": float(estim["model_mismatch_norm"]),
        "input_correlation_norm": float(estim["input_correlation_norm"]),
        "error_bound": float(estim["error_bound"]),
        "pair_coverage": float(
            (estim["total_mask"] > 1).sum() / max(estim["total_mask"].size, 1)
        ),
        "weight_correlation": float(np.corrcoef(true_W.ravel(), approx_W.ravel())[0, 1]),
    }

    # Edge detection: use > 0 threshold (natural for non-negative constrained
    # estimates where zero means "no edge").  The raw estimate is dense (most
    # entries > 0 after non-negativity clip) so it will have high recall but
    # lower precision.  Granger refinement zeros non-causal entries, improving
    # precision while potentially reducing recall.
    true_edges = (np.abs(true_W) > 0).astype(float)
    est_edges = (approx_W > 0).astype(float)
    opt_edges = (optim_W > 0).astype(float)
    np.fill_diagonal(true_edges, 0)
    np.fill_diagonal(est_edges, 0)
    np.fill_diagonal(opt_edges, 0)

    def _precision_recall(pred, truth):
        tp = float(np.sum((pred == 1) & (truth == 1)))
        fp = float(np.sum((pred == 1) & (truth == 0)))
        fn = float(np.sum((pred == 0) & (truth == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return prec, rec

    var_edges = (var_W > 0).astype(float)
    glm_edges = (glm_W > 0).astype(float)
    np.fill_diagonal(var_edges, 0)
    np.fill_diagonal(glm_edges, 0)
    est_p, est_r = _precision_recall(est_edges, true_edges)
    opt_p, opt_r = _precision_recall(opt_edges, true_edges)
    var_p, var_r = _precision_recall(var_edges, true_edges)
    glm_p, glm_r = _precision_recall(glm_edges, true_edges)
    distances["estimate_precision"] = est_p
    distances["estimate_recall"] = est_r
    distances["optimized_precision"] = opt_p
    distances["optimized_recall"] = opt_r
    distances["var_precision"] = var_p
    distances["var_recall"] = var_r
    distances["glm_precision"] = glm_p
    distances["glm_recall"] = glm_r

    if return_matrices:
        matrices = {
            "true_W": true_W, "approx_W": approx_W, "optim_W": optim_W,
            "cov_x": cov_x, "cov_dtx": cov_dtx,
        }
        return distances, matrices

    return distances


# ============================================================================
# Experiment configurations (matching run_experiments.py)
# ============================================================================


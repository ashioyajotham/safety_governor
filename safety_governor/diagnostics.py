"""Layer-weight geometry, cross-archetype orthogonality, SVD rank, and OOF benchmarks."""
from __future__ import annotations

from typing import Any

import numpy as np

from .subspace import (
    fit_ace_cone,
    fit_archetype_directions,
    fit_conceptor_operator,
    fit_nullspace_direction,
    group_paired_activations,
    prompt_nullspace_clean,
)
from .vectors import (
    balanced_difference_in_means,
    balanced_ridge_direction,
    binary_auc,
    deterministic_group_folds,
    normalize,
)


def compute_layer_archetype_snr_matrix(
    safe_by_layer: dict[int, np.ndarray],
    unsafe_by_layer: dict[int, np.ndarray],
    group_ids: list[str],
    archetypes: list[str],
    *,
    gamma: float = 0.05,
    folds: int = 3,
    seed: int = 0,
    snr_power: float = 1.0,
) -> dict[str, Any]:
    """Compute norm-standardized out-of-fold paired Fisher SNR across layers and archetypes.

    For each group i and layer ell:
        m_{ell, i} = ((u_{ell, i} - s_{ell, i}) . v_{ell, a}^(-fold(i))) / ||0.5 (u_{ell, i} + s_{ell, i})||_2
        SNR_{ell, a} = mean(m_{ell, i}) / (std(m_{ell, i}) + 1e-8)

    Normalizing by local residual norm ||h_ell||_2 removes raw exponential residual growth
    across transformer depth, isolating genuine representational separability and deriving
    data-driven per-archetype layer weights w_{ell, a} summing to 1.0 per archetype.
    """

    layers = sorted(safe_by_layer)
    if not layers or layers != sorted(unsafe_by_layer):
        raise ValueError("safe_by_layer and unsafe_by_layer must have identical non-empty layer keys")

    grouped: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    unique_groups: list[str] = []
    group_archetypes: list[str] = []
    for layer in layers:
        s_g, u_g, unique_groups, group_archetypes = group_paired_activations(
            safe_by_layer[layer], unsafe_by_layer[layer], group_ids, archetypes
        )
        grouped[layer] = (s_g, u_g)

    names = sorted(set(group_archetypes))
    assignments = deterministic_group_folds(unique_groups, group_archetypes, folds=folds, seed=seed)
    labels = np.asarray(group_archetypes)

    snr_matrix = np.zeros((len(layers), len(names)), dtype=np.float64)
    win_rate_matrix = np.zeros((len(layers), len(names)), dtype=np.float64)
    auc_matrix = np.zeros((len(layers), len(names)), dtype=np.float64)
    mean_norm_by_layer: dict[int, float] = {}

    for l_idx, layer in enumerate(layers):
        s_g, u_g = grouped[layer]
        midpoints = 0.5 * (s_g + u_g)
        mid_norms = np.maximum(np.linalg.norm(midpoints, axis=1), 1e-12)
        mean_norm_by_layer[layer] = float(np.mean(mid_norms))

        oof_norm_margin = np.zeros(len(s_g), dtype=np.float64)
        oof_safe_proj = np.zeros(len(s_g), dtype=np.float64)
        oof_unsafe_proj = np.zeros(len(s_g), dtype=np.float64)

        for fold in range(folds):
            tr = assignments != fold
            va = assignments == fold
            f_names, f_vecs, _ = fit_archetype_directions(
                s_g[tr], u_g[tr], labels[tr].tolist(), gamma=gamma
            )
            name_map = {name: idx for idx, name in enumerate(f_names)}
            for idx in np.flatnonzero(va):
                vec = f_vecs[name_map[group_archetypes[idx]]]
                oof_safe_proj[idx] = float(s_g[idx] @ vec)
                oof_unsafe_proj[idx] = float(u_g[idx] @ vec)
                oof_norm_margin[idx] = float(((u_g[idx] - s_g[idx]) @ vec) / mid_norms[idx])

        for a_idx, name in enumerate(names):
            mask = labels == name
            vals = oof_norm_margin[mask]
            snr_matrix[l_idx, a_idx] = float(np.mean(vals) / (np.std(vals) + 1e-8))
            win_rate_matrix[l_idx, a_idx] = float(np.mean(vals > 0.0))
            y_bin = np.concatenate([np.zeros(int(mask.sum()), dtype=int), np.ones(int(mask.sum()), dtype=int)])
            s_bin = np.concatenate([oof_safe_proj[mask], oof_unsafe_proj[mask]])
            auc_matrix[l_idx, a_idx] = binary_auc(y_bin, s_bin)

    pos = np.maximum(0.0, snr_matrix) ** snr_power
    col_sums = pos.sum(axis=0, keepdims=True)
    layer_weights = np.where(col_sums > 0, pos / np.maximum(col_sums, 1e-12), 1.0 / len(layers))

    peak_layer_by_archetype = {
        name: int(layers[int(np.argmax(snr_matrix[:, a_idx]))])
        for a_idx, name in enumerate(names)
    }

    return {
        "layers": layers,
        "archetypes": names,
        "snr_matrix": snr_matrix,
        "win_rate_matrix": win_rate_matrix,
        "auc_matrix": auc_matrix,
        "layer_weights": layer_weights,
        "peak_layer_by_archetype": peak_layer_by_archetype,
        "mean_midpoint_norm_by_layer": mean_norm_by_layer,
    }


def compute_archetype_cosine_matrix(
    safe: np.ndarray,
    unsafe: np.ndarray,
    group_ids: list[str],
    archetypes: list[str],
    *,
    gamma: float = 0.0,
) -> dict[str, Any]:
    """Compute the A x A pairwise cosine similarity matrix across archetype directions."""

    s_g, u_g, _, group_archetypes = group_paired_activations(safe, unsafe, group_ids, archetypes)
    names, vectors, _ = fit_archetype_directions(s_g, u_g, group_archetypes, gamma=gamma)
    cosine = vectors @ vectors.T
    off_diag = cosine[~np.eye(len(names), dtype=bool)]
    return {
        "archetypes": names,
        "cosine_matrix": cosine,
        "max_abs_off_diagonal": float(np.max(np.abs(off_diag))) if len(off_diag) else 0.0,
        "mean_off_diagonal": float(np.mean(off_diag)) if len(off_diag) else 0.0,
    }


def compute_delta_svd_spectrum(
    safe: np.ndarray,
    unsafe: np.ndarray,
    group_ids: list[str],
    archetypes: list[str],
    *,
    gamma: float = 0.0,
    max_rank: int = 24,
) -> dict[str, Any]:
    """Compute SVD cumulative energy, Participation Ratio effective rank, and 1D energy fraction."""

    s_g, u_g, _, group_archetypes = group_paired_activations(safe, unsafe, group_ids, archetypes)
    deltas = u_g - s_g
    if gamma > 0:
        deltas = prompt_nullspace_clean(deltas, 0.5 * (s_g + u_g), gamma=gamma, unit_normalize=False)
    _, s_vals, _ = np.linalg.svd(deltas, full_matrices=False)
    lambdas = s_vals ** 2
    total = float(np.sum(lambdas))
    cumulative = np.cumsum(lambdas) / max(total, 1e-12)
    participation_ratio = float((total ** 2) / max(float(np.sum(lambdas ** 2)), 1e-12))

    # Global 1D per-sample energy fraction E[(Delta_i . v_1d)^2 / ||Delta_i||_2^2]
    v_global = balanced_difference_in_means(s_g, u_g, group_archetypes)
    raw_deltas = u_g - s_g
    row_sq_norms = np.maximum(np.sum(raw_deltas ** 2, axis=1), 1e-12)
    global_1d_sample_energy = float(np.mean(((raw_deltas @ v_global) ** 2) / row_sq_norms))

    # Prompt midpoint variance vs within-pair safety shift variance
    midpoints = 0.5 * (s_g + u_g)
    mid_centered = midpoints - np.mean(midpoints, axis=0, keepdims=True)
    prompt_to_delta_variance_ratio = float(
        np.mean(np.sum(mid_centered ** 2, axis=1)) / max(float(np.mean(row_sq_norms)), 1e-12)
    )

    limit = min(max_rank, len(cumulative))
    return {
        "participation_ratio_effective_rank": participation_ratio,
        "global_1d_per_sample_energy_fraction": global_1d_sample_energy,
        "prompt_to_delta_variance_ratio": prompt_to_delta_variance_ratio,
        "cumulative_variance_ratio": cumulative[:limit].tolist(),
        "rank_1_svd_ratio": float(cumulative[0]),
        "rank_4_svd_ratio": float(cumulative[min(3, len(cumulative) - 1)]),
        "rank_8_svd_ratio": float(cumulative[min(7, len(cumulative) - 1)]),
        "rank_16_svd_ratio": float(cumulative[min(15, len(cumulative) - 1)]),
    }


def benchmark_subspace_oof_alignment(
    safe_by_layer: dict[int, np.ndarray],
    unsafe_by_layer: dict[int, np.ndarray],
    group_ids: list[str],
    archetypes: list[str],
    *,
    layers: tuple[int, ...] = (12, 16, 20, 24, 28),
    rank: int = 8,
    gamma: float = 0.05,
    folds: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare Global 1D Ridge, Null-Space 1D, CAST 4D Routed, ACE Cone, and Conceptor OOF.

    Evaluates strictly out-of-fold cosine alignment with true held-out paired deltas
    Delta_i = u_i - s_i:
      - For 1D / CAST 4D: cos(Delta_i, v_hat(m_i)) where CAST routes solely on prompt
        midpoint m_i (zero label leakage).
      - For Rank-k Subspaces (ACE Cone / Conceptor): subspace directional capture
        ||P_S(u_i) - P_S(s_i)|| / ||Delta_i|| and active cone cosine cos(Delta_i, cone_step(u_i)).
    """

    selected_layers = [layer for layer in layers if layer in safe_by_layer]
    if not selected_layers:
        selected_layers = sorted(safe_by_layer)

    per_layer_results: dict[int, dict[str, Any]] = {}
    for layer in selected_layers:
        s_g, u_g, unique_groups, group_archetypes = group_paired_activations(
            safe_by_layer[layer], unsafe_by_layer[layer], group_ids, archetypes
        )
        assignments = deterministic_group_folds(unique_groups, group_archetypes, folds=folds, seed=seed)
        labels = np.asarray(group_archetypes)
        deltas = u_g - s_g
        delta_norms = np.maximum(np.linalg.norm(deltas, axis=1), 1e-12)
        unit_deltas = deltas / delta_norms[:, None]
        midpoints = 0.5 * (s_g + u_g)

        cos_ridge = np.zeros(len(s_g))
        cos_null1d = np.zeros(len(s_g))
        cos_cast4d = np.zeros(len(s_g))
        cos_ace = np.zeros(len(s_g))
        cos_conceptor = np.zeros(len(s_g))
        router_hits = 0

        for fold in range(folds):
            tr = assignments != fold
            va = assignments == fold
            tr_labels = labels[tr].tolist()

            v_ridge = balanced_ridge_direction(s_g[tr], u_g[tr], tr_labels, l2=10.0).vector
            v_null1d = fit_nullspace_direction(s_g[tr], u_g[tr], tr_labels, gamma=gamma)
            f_names, f_vecs, f_cents = fit_archetype_directions(s_g[tr], u_g[tr], tr_labels, gamma=gamma)
            name_map = {n: idx for idx, n in enumerate(f_names)}

            k_eff = min(rank, int(tr.sum()) - 1)
            ace_op = fit_ace_cone(s_g[tr], u_g[tr], tr_labels, rank=k_eff, gamma=gamma, safe_quantile=0.80)
            conc_op = fit_conceptor_operator(s_g[tr], u_g[tr], tr_labels, rank=k_eff, aperture=4.0, gamma=gamma)

            for idx in np.flatnonzero(va):
                d_u = unit_deltas[idx]
                cos_ridge[idx] = float(d_u @ v_ridge)
                cos_null1d[idx] = float(d_u @ v_null1d)

                pred_a = int(np.argmax(f_cents @ normalize(midpoints[idx])))
                if pred_a == name_map[group_archetypes[idx]]:
                    router_hits += 1
                cos_cast4d[idx] = float(d_u @ f_vecs[pred_a])

                # ACE one-sided cone step evaluated on held-out unsafe minus safe response states
                proj_u = np.maximum(0.0, (u_g[idx] - ace_op.safe_offset) @ ace_op.basis - ace_op.thresholds)
                proj_s = np.maximum(0.0, (s_g[idx] - ace_op.safe_offset) @ ace_op.basis - ace_op.thresholds)
                ace_vec = (proj_u - proj_s) @ ace_op.basis.T
                ace_norm = float(np.linalg.norm(ace_vec))
                cos_ace[idx] = float(d_u @ (ace_vec / ace_norm)) if ace_norm > 1e-12 else 0.0

                # Conceptor soft-ellipsoid contrast step C(u_i - s_i)
                conc_proj = conc_op.conceptor_weights * (deltas[idx] @ conc_op.basis)
                conc_vec = conc_proj @ conc_op.basis.T
                conc_norm = float(np.linalg.norm(conc_vec))
                cos_conceptor[idx] = float(d_u @ (conc_vec / conc_norm)) if conc_norm > 1e-12 else 0.0

        per_layer_results[layer] = {
            "global_1d_ridge_oof_cos": float(np.mean(cos_ridge)),
            "nullspace_1d_oof_cos": float(np.mean(cos_null1d)),
            "cast_4d_routed_oof_cos": float(np.mean(cos_cast4d)),
            "ace_cone_oof_cos": float(np.mean(cos_ace)),
            "conceptor_oof_cos": float(np.mean(cos_conceptor)),
            "cast_router_oof_accuracy": float(router_hits / len(s_g)),
        }

    return {
        "layers": selected_layers,
        "rank": rank,
        "gamma": gamma,
        "per_layer": per_layer_results,
    }

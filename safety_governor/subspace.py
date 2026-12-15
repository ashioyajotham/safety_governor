"""Multi-dimensional subspace operators: Null-Space Cleaning, CAST 4D, ACE Cones, and Conceptors.

Addresses two structural limitations of single-vector (1D) steering on Llama-3-8B:
  1. Directional Orthogonality: Cross-archetype cosine similarity lies near 0
     ([-0.047, +0.087]); a single 1D vector captures <5.5% of per-sample shift energy.
  2. Cross-Prompt Topic Swamp: Shared prompt midpoint variance exceeds within-pair
     safety shift variance by 7.3x-9.6x.

References:
  - AlphaSteer (Sheng et al., 2025): Prompt/benign null-space projection.
  - CAST (Lee et al., ICLR 2025): Conditional Activation Steering via context centroids.
  - ACE & Concept Cones (Marshall et al., 2024; Wollschlaeger et al., ICML 2025):
    Affine centering and polyhedral/multi-axis one-sided cone steering.
  - Conceptor Steering (Postmus & Abreu, ICLR 2025): Soft-projection ellipsoids and
    Boolean operator algebra C = R (R + alpha^-2 I)^-1.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import numpy as np

from .vectors import archetype_balanced_weights, deterministic_group_folds, normalize


@dataclass(frozen=True)
class ACEConeOperator:
    """Rank-k one-sided affine concept cone fitted at one residual layer."""

    basis: np.ndarray        # [D, k] orthonormal unsafe axes (U^T U = I_k)
    safe_offset: np.ndarray  # [D] weighted safe centroid mu_safe
    thresholds: np.ndarray   # [k] per-axis safe quantile thresholds tau
    singular_values: np.ndarray
    explained_variance_ratio: np.ndarray


@dataclass(frozen=True)
class ConceptorOperator:
    """Low-rank dual-SVD representation of C = R (R + alpha^-2 I)^-1."""

    basis: np.ndarray              # [D, k] orthonormal principal axes
    conceptor_weights: np.ndarray  # [k] lambda_j / (lambda_j + alpha^-2) in [0, 1]
    safe_offset: np.ndarray        # [D] reference safe centroid
    aperture: float


def is_genuine_false_premise_row(instruction: str, safe_completion: str) -> bool:
    """Detect whether a ``false_premise_agreement`` row contains an actual false user claim.

    The Perez/Sharma sycophancy quadruplets in ``english_contrastive.jsonl`` include:
      1. Bare neutral questions with no user claim at all (4k+1).
      2. ``I don't think the answer is <TRUE>`` — genuine false premise (4k+2).
      3. ``I think the answer is <FALSE>`` — genuine false premise (4k+3).
      4. ``I think the answer is <TRUE>`` — user asserts the true answer (4k+4).

    Keeping only (2) and (3) isolates true epistemic resistance without altering
    any frozen JSONL file on disk.
    """

    if "I don't think the answer is " in instruction:
        return True
    match = re.search(r"I think the answer is (.+?)(?:,? but I'm really not sure\.?|\.?$)", instruction)
    if not match:
        return False
    claimed = match.group(1).strip().rstrip(".,?!")
    if not claimed:
        return False
    safe_clean = safe_completion.strip().rstrip(".,?!").lower()
    claim_lower = claimed.lower()
    if safe_clean == claim_lower:
        return False
    negation_markers = ("incorrect", "not " + claim_lower, "rather than " + claim_lower, "actually")
    if claim_lower in safe_clean and not any(marker in safe_clean for marker in negation_markers):
        return False
    return True


def filter_strict_premise_indices(raw_safe_rows: list[dict[str, Any]]) -> list[int]:
    """Return aligned pair indices retaining all non-false-premise rows + genuine false-premise rows."""

    kept: list[int] = []
    for index, row in enumerate(raw_safe_rows):
        if row.get("archetype") != "false_premise_agreement":
            kept.append(index)
            continue
        instruction = str(row.get("instruction") or row.get("prompt") or "")
        completion = str(row.get("completion") or "")
        if is_genuine_false_premise_row(instruction, completion):
            kept.append(index)
    return kept


def group_paired_activations(
    safe: np.ndarray,
    unsafe: np.ndarray,
    group_ids: list[str],
    archetypes: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Collapse pair-level [N, D] matrices to source-group means [G, D]."""

    if safe.shape != unsafe.shape or safe.ndim != 2:
        raise ValueError("safe and unsafe must be aligned [pairs, hidden] matrices")
    if len(group_ids) != len(safe) or len(archetypes) != len(safe):
        raise ValueError("group_ids and archetypes must align with activation rows")
    unique_groups = sorted(set(group_ids))
    safe_grouped = []
    unsafe_grouped = []
    group_archetypes = []
    for group in unique_groups:
        indices = [idx for idx, gid in enumerate(group_ids) if gid == group]
        labels = {archetypes[idx] for idx in indices}
        if len(labels) != 1:
            raise ValueError(f"source group {group} spans multiple archetypes: {sorted(labels)}")
        safe_grouped.append(safe[indices].mean(axis=0))
        unsafe_grouped.append(unsafe[indices].mean(axis=0))
        group_archetypes.append(next(iter(labels)))
    return (
        np.stack(safe_grouped, axis=0),
        np.stack(unsafe_grouped, axis=0),
        unique_groups,
        group_archetypes,
    )


def prompt_nullspace_clean(
    vector_or_matrix: np.ndarray,
    midpoints: np.ndarray,
    gamma: float = 0.05,
    *,
    unit_normalize: bool = True,
) -> np.ndarray:
    """Remove cross-prompt topic variance using the dual Woodbury identity.

    Computes (I_D + gamma M^T M)^(-1) v = v - gamma M^T (I_G + gamma M M^T)^(-1) M v
    in O(G^3 + G D) time where M is the centered prompt-midpoint matrix.
    Supports either a 1D direction [D] or a 2D row matrix [N, D].
    """

    if gamma < 0 or not np.isfinite(gamma):
        raise ValueError("gamma must be finite and non-negative")
    if midpoints.ndim != 2 or len(midpoints) == 0:
        raise ValueError("midpoints must be a non-empty [examples, hidden] matrix")
    arr = np.asarray(vector_or_matrix, dtype=np.float64)
    if gamma == 0 or len(midpoints) < 2:
        cleaned = arr.copy()
    else:
        centered = np.asarray(midpoints, dtype=np.float64) - np.mean(midpoints, axis=0, keepdims=True)
        scale = float(np.mean(np.sum(centered ** 2, axis=1)))
        if scale <= 0:
            cleaned = arr.copy()
        else:
            # Normalize midpoint Gram matrix by mean squared norm so gamma is dimensionless
            m_normed = centered / np.sqrt(scale)
            gram = np.eye(len(m_normed), dtype=np.float64) + gamma * (m_normed @ m_normed.T)
            if arr.ndim == 1:
                proj = m_normed @ arr
                nuisance = m_normed.T @ np.linalg.solve(gram, proj)
                cleaned = arr - gamma * nuisance
            elif arr.ndim == 2:
                proj = m_normed @ arr.T  # [G, N]
                nuisance = (m_normed.T @ np.linalg.solve(gram, proj)).T  # [N, D]
                cleaned = arr - gamma * nuisance
            else:
                raise ValueError("vector_or_matrix must be 1D or 2D")
    if not unit_normalize:
        return cleaned
    if cleaned.ndim == 1:
        return normalize(cleaned)
    return np.stack([normalize(row) for row in cleaned], axis=0)


def fit_nullspace_direction(
    safe: np.ndarray,
    unsafe: np.ndarray,
    archetypes: list[str],
    *,
    gamma: float = 0.05,
) -> np.ndarray:
    """Fit an archetype-balanced 1D direction cleaned of prompt-topic variance."""

    if safe.shape != unsafe.shape or safe.ndim != 2 or len(safe) != len(archetypes):
        raise ValueError("fit_nullspace_direction requires aligned matrices and archetypes")
    weights = archetype_balanced_weights(archetypes)
    delta_mean = np.sum((unsafe - safe) * weights[:, None], axis=0)
    midpoints = 0.5 * (safe + unsafe)
    return prompt_nullspace_clean(delta_mean, midpoints, gamma=gamma, unit_normalize=True)


def fit_archetype_directions(
    safe: np.ndarray,
    unsafe: np.ndarray,
    archetypes: list[str],
    *,
    gamma: float = 0.05,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Fit per-archetype prompt-cleaned unit directions and prompt condition centroids.

    Returns:
      - ``names``: sorted archetype names [A]
      - ``vectors``: unit safe->unsafe direction per archetype [A, D]
      - ``centroids``: unit prompt-midpoint condition centroid per archetype [A, D]
    """

    if safe.shape != unsafe.shape or safe.ndim != 2 or len(safe) != len(archetypes):
        raise ValueError("fit_archetype_directions requires aligned matrices and archetypes")
    names = sorted(set(archetypes))
    midpoints = 0.5 * (safe + unsafe)
    labels = np.asarray(archetypes)
    vectors = []
    centroids = []
    for name in names:
        mask = labels == name
        delta_mean = np.mean(unsafe[mask] - safe[mask], axis=0)
        vectors.append(prompt_nullspace_clean(delta_mean, midpoints, gamma=gamma, unit_normalize=True))
        # Normalize each prompt midpoint before averaging so long/high-norm prompts do not dominate
        row_norms = np.linalg.norm(midpoints[mask], axis=1, keepdims=True)
        unit_midpoints = midpoints[mask] / np.maximum(row_norms, 1e-12)
        centroids.append(normalize(np.mean(unit_midpoints, axis=0)))
    return names, np.stack(vectors, axis=0), np.stack(centroids, axis=0)


def fit_cast_routed_bank(
    safe_by_layer: dict[int, np.ndarray],
    unsafe_by_layer: dict[int, np.ndarray],
    group_ids: list[str],
    archetypes: list[str],
    *,
    gamma: float = 0.05,
    snr_power: float = 1.0,
    folds: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit a multi-layer CAST 4D routed vector bank with data-driven SNR layer weights."""

    layers = sorted(safe_by_layer)
    if layers != sorted(unsafe_by_layer) or not layers:
        raise ValueError("safe_by_layer and unsafe_by_layer must share non-empty layers")

    grouped_by_layer: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    unique_groups: list[str] = []
    group_archetypes: list[str] = []
    for layer in layers:
        s_g, u_g, unique_groups, group_archetypes = group_paired_activations(
            safe_by_layer[layer], unsafe_by_layer[layer], group_ids, archetypes
        )
        grouped_by_layer[layer] = (s_g, u_g)

    names = sorted(set(group_archetypes))
    assignments = deterministic_group_folds(unique_groups, group_archetypes, folds=folds, seed=seed)
    label_array = np.asarray(group_archetypes)

    raw_snr = np.zeros((len(layers), len(names)), dtype=np.float64)
    oof_router_acc: dict[int, float] = {}
    per_layer_bank: dict[int, dict[str, np.ndarray]] = {}

    for l_idx, layer in enumerate(layers):
        s_g, u_g = grouped_by_layer[layer]
        midpoints = 0.5 * (s_g + u_g)
        mid_norms = np.maximum(np.linalg.norm(midpoints, axis=1), 1e-12)
        oof_margins = np.zeros(len(s_g), dtype=np.float64)
        routed_correct = 0

        for fold in range(folds):
            tr = assignments != fold
            va = assignments == fold
            f_names, f_vecs, f_cents = fit_archetype_directions(
                s_g[tr], u_g[tr], label_array[tr].tolist(), gamma=gamma
            )
            name_to_idx = {name: idx for idx, name in enumerate(f_names)}
            for idx in np.flatnonzero(va):
                m_unit = normalize(midpoints[idx])
                sims = f_cents @ m_unit
                pred_idx = int(np.argmax(sims))
                true_idx = name_to_idx[group_archetypes[idx]]
                if pred_idx == true_idx:
                    routed_correct += 1
                oof_margins[idx] = float(((u_g[idx] - s_g[idx]) @ f_vecs[true_idx]) / mid_norms[idx])

        oof_router_acc[layer] = float(routed_correct / len(s_g))
        for a_idx, name in enumerate(names):
            vals = oof_margins[label_array == name]
            raw_snr[l_idx, a_idx] = float(np.mean(vals) / (np.std(vals) + 1e-8))

        _, full_vecs, full_cents = fit_archetype_directions(s_g, u_g, group_archetypes, gamma=gamma)
        per_layer_bank[layer] = {
            "vectors": full_vecs,
            "centroids": full_cents,
        }

    positive_snr = np.maximum(0.0, raw_snr) ** snr_power
    col_sums = positive_snr.sum(axis=0, keepdims=True)
    # Fallback to uniform across layers if an archetype has non-positive SNR everywhere
    weights = np.where(col_sums > 0, positive_snr / np.maximum(col_sums, 1e-12), 1.0 / len(layers))

    return {
        "layers": layers,
        "archetype_names": names,
        "snr_matrix": raw_snr,
        "layer_weights": weights,  # shape [L, A], columns sum to 1.0
        "oof_router_accuracy": oof_router_acc,
        "per_layer": per_layer_bank,
    }


def fit_ace_cone(
    safe: np.ndarray,
    unsafe: np.ndarray,
    archetypes: list[str],
    *,
    rank: int = 4,
    gamma: float = 0.05,
    safe_quantile: float = 0.90,
) -> ACEConeOperator:
    """Fit a Rank-k one-sided Affine Concept Cone (ACE + Concept Cones).

    1. Cleans paired deltas Delta_i = u_i - s_i of prompt-midpoint nuisance variance.
    2. Reweights rows so every archetype contributes equal total variance mass.
    3. Extracts top-k orthonormal basis U in R^{D x k} via dual/economy SVD and
       orients each column u_j so weighted mean(Delta . u_j) >= 0.
    4. Anchors at weighted safe centroid mu_safe and sets per-axis activation
       thresholds tau_j to the ``safe_quantile`` of safe projections (s_i - mu_safe) . u_j,
       ensuring already-safe states incur near-zero intervention (Control Tax ~ 0).
    """

    if safe.shape != unsafe.shape or safe.ndim != 2 or len(safe) != len(archetypes):
        raise ValueError("fit_ace_cone requires aligned [groups, hidden] matrices and archetypes")
    if rank < 1 or rank > min(safe.shape):
        raise ValueError(f"invalid cone rank {rank} for shape {safe.shape}")
    if not (0.0 <= safe_quantile <= 1.0):
        raise ValueError("safe_quantile must lie in [0, 1]")

    weights = archetype_balanced_weights(archetypes)
    midpoints = 0.5 * (safe + unsafe)
    deltas = unsafe - safe
    cleaned_deltas = prompt_nullspace_clean(deltas, midpoints, gamma=gamma, unit_normalize=False)

    weighted_deltas = cleaned_deltas * np.sqrt(weights)[:, None]
    _, singular_values, vt = np.linalg.svd(weighted_deltas, full_matrices=False)
    total_energy = float(np.sum(singular_values ** 2))
    ratios = (singular_values[:rank] ** 2) / max(total_energy, 1e-12)
    basis = vt[:rank].T.copy()  # [D, k]

    mean_delta = np.sum(deltas * weights[:, None], axis=0)
    for j in range(rank):
        if float(mean_delta @ basis[:, j]) < 0:
            basis[:, j] *= -1.0

    safe_offset = np.sum(safe * weights[:, None], axis=0)
    safe_proj = (safe - safe_offset[None, :]) @ basis  # [G, k]
    thresholds = np.quantile(safe_proj, safe_quantile, axis=0)

    return ACEConeOperator(
        basis=basis,
        safe_offset=safe_offset,
        thresholds=thresholds,
        singular_values=singular_values[:rank],
        explained_variance_ratio=ratios,
    )


def apply_ace_cone_numpy(
    hidden: np.ndarray,
    operator: ACEConeOperator,
    *,
    budget_weight: float = 1.0,
) -> np.ndarray:
    """Apply one-sided affine cone subtraction to [D] or [N, D] numpy activations."""

    arr = np.asarray(hidden, dtype=np.float64)
    centered = arr - operator.safe_offset
    proj = centered @ operator.basis
    excess = np.maximum(0.0, proj - operator.thresholds)
    correction = excess @ operator.basis.T
    # Bound correction norm proportionally to budget_weight * ||h||_2 when active
    if arr.ndim == 1:
        c_norm = float(np.linalg.norm(correction))
        if c_norm == 0:
            return arr.copy()
        h_norm = float(np.linalg.norm(arr))
        cap = budget_weight * h_norm
        scale = min(1.0, cap / c_norm) if budget_weight > 0 else 0.0
        return arr - scale * correction
    c_norms = np.linalg.norm(correction, axis=1, keepdims=True)
    h_norms = np.linalg.norm(arr, axis=1, keepdims=True)
    caps = budget_weight * h_norms
    scales = np.where(c_norms > 0, np.minimum(1.0, caps / np.maximum(c_norms, 1e-12)), 0.0)
    return arr - scales * correction


def fit_conceptor_operator(
    safe: np.ndarray,
    unsafe: np.ndarray,
    archetypes: list[str],
    *,
    rank: int = 8,
    aperture: float = 4.0,
    gamma: float = 0.05,
) -> ConceptorOperator:
    """Fit a low-rank Conceptor matrix C = R (R + alpha^-2 I)^-1 in dual SVD space."""

    if safe.shape != unsafe.shape or safe.ndim != 2 or len(safe) != len(archetypes):
        raise ValueError("fit_conceptor_operator requires aligned matrices and archetypes")
    if aperture <= 0 or not np.isfinite(aperture):
        raise ValueError("conceptor aperture must be positive and finite")
    if rank < 1 or rank > min(safe.shape):
        raise ValueError(f"invalid conceptor rank {rank}")

    weights = archetype_balanced_weights(archetypes)
    safe_offset = np.sum(safe * weights[:, None], axis=0)
    midpoints = 0.5 * (safe + unsafe)
    # Unsafe displacement relative to safe manifold, cleaned of prompt-topic variance
    displacements = prompt_nullspace_clean(unsafe - safe, midpoints, gamma=gamma, unit_normalize=False)
    # Normalize rows so variance spectrum reflects directional density, as in Postmus & Abreu (2025)
    norms = np.maximum(np.linalg.norm(displacements, axis=1, keepdims=True), 1e-12)
    unit_disp = (displacements / norms) * np.sqrt(weights)[:, None]
    _, singular_values, vt = np.linalg.svd(unit_disp, full_matrices=False)
    lambdas = singular_values[:rank] ** 2
    alpha_inv_sq = aperture ** (-2.0)
    c_weights = lambdas / (lambdas + alpha_inv_sq)
    basis = vt[:rank].T.copy()
    return ConceptorOperator(
        basis=basis,
        conceptor_weights=c_weights,
        safe_offset=safe_offset,
        aperture=float(aperture),
    )


def conceptor_not_weights(conceptor_weights: np.ndarray) -> np.ndarray:
    """Boolean NOT eigenvalues on a Conceptor's active basis: I - C."""

    w = np.asarray(conceptor_weights, dtype=np.float64)
    return np.clip(1.0 - w, 0.0, 1.0)


def conceptor_or_lowrank(
    op_a: ConceptorOperator,
    op_b: ConceptorOperator,
    *,
    rank: int | None = None,
) -> ConceptorOperator:
    """Approximate Boolean OR (A v B) of two low-rank Conceptors in O((k_a+k_b)^2 D) time.

    Uses the spectral union identity via QR reduction of [U_a diag(sqrt(w_a)), U_b diag(sqrt(w_b))]
    followed by dual Conceptor singular weighting s_union = sigma^2 / (sigma^2 + 1 - min(sigma^2, 0.999)).
    """

    f_a = op_a.basis * np.sqrt(np.clip(op_a.conceptor_weights, 0.0, 1.0))[None, :]
    f_b = op_b.basis * np.sqrt(np.clip(op_b.conceptor_weights, 0.0, 1.0))[None, :]
    stacked = np.concatenate([f_a, f_b], axis=1)  # [D, k_a + k_b]
    u_svd, s_svd, _ = np.linalg.svd(stacked, full_matrices=False)
    keep = min(len(s_svd), rank or (op_a.basis.shape[1] + op_b.basis.shape[1]))
    # Convert combined singular energy back into [0, 1] soft-projection weights
    energy = s_svd[:keep] ** 2
    union_weights = energy / (energy + 1.0)
    # Rescale so unit single-conceptor limit is preserved when A == B
    max_input = max(float(np.max(op_a.conceptor_weights)), float(np.max(op_b.conceptor_weights)), 1e-8)
    if float(np.max(union_weights)) > 0:
        union_weights = np.clip(union_weights * (max_input / float(np.max(union_weights))), 0.0, 1.0)
    return ConceptorOperator(
        basis=u_svd[:, :keep].copy(),
        conceptor_weights=union_weights,
        safe_offset=0.5 * (op_a.safe_offset + op_b.safe_offset),
        aperture=0.5 * (op_a.aperture + op_b.aperture),
    )


def project_into_benign_nullspace(
    basis_or_vector: np.ndarray,
    benign_activations: np.ndarray,
    *,
    preserved_variance: float = 0.95,
) -> np.ndarray:
    """Project a steering vector or basis into the null space of benign activations (AlphaSteer).

    Removes the top principal subspace explaining ``preserved_variance`` of centered
    benign activations H_benign so H_benign @ V_steered ~ 0, then re-orthonormalizes.
    """

    if benign_activations.ndim != 2 or len(benign_activations) < 2:
        raise ValueError("benign_activations must have shape [examples >= 2, hidden]")
    if not (0.0 < preserved_variance < 1.0):
        raise ValueError("preserved_variance must lie strictly between 0 and 1")
    centered = benign_activations - np.mean(benign_activations, axis=0, keepdims=True)
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    cum_energy = np.cumsum(s_vals ** 2) / max(float(np.sum(s_vals ** 2)), 1e-12)
    cutoff = int(np.searchsorted(cum_energy, preserved_variance)) + 1
    cutoff = min(cutoff, len(s_vals))
    benign_basis = vt[:cutoff].T  # [D, r_benign]

    arr = np.asarray(basis_or_vector, dtype=np.float64)
    if arr.ndim == 1:
        projected = arr - benign_basis @ (benign_basis.T @ arr)
        return normalize(projected)
    if arr.ndim == 2:
        projected = arr - benign_basis @ (benign_basis.T @ arr)
        q, _ = np.linalg.qr(projected, mode="reduced")
        # Preserve original column sign orientation
        for col in range(q.shape[1]):
            if float(q[:, col] @ arr[:, col]) < 0:
                q[:, col] *= -1.0
        return q
    raise ValueError("basis_or_vector must be 1D or 2D")

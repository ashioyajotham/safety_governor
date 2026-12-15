"""Linear 1D steering-direction estimators, Ridge selection, and cluster bootstrap."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class RidgeDirection:
    """Unit Ridge direction plus affine projection calibration."""

    vector: np.ndarray
    threshold: float
    score_scale: float
    raw_norm: float
    l2: float


def normalize(vector: np.ndarray) -> np.ndarray:
    """Scale a 1D vector to unit Euclidean norm."""

    norm = np.linalg.norm(vector)
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("cannot normalize a zero or non-finite vector")
    return vector / norm


def archetype_balanced_weights(archetypes: list[str]) -> np.ndarray:
    """Assign every archetype equal total mass and every row within it equal mass."""

    labels = np.asarray(archetypes)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("archetypes must be a non-empty one-dimensional list")
    unique = np.unique(labels)
    weights = np.zeros(len(labels), dtype=float)
    for label in unique:
        mask = labels == label
        weights[mask] = 1.0 / (len(unique) * int(mask.sum()))
    return weights


def difference_in_means(safe: np.ndarray, unsafe: np.ndarray) -> np.ndarray:
    """Difference-in-means unit vector pointing safe -> unsafe."""

    if safe.ndim != 2 or unsafe.ndim != 2 or safe.shape[1:] != unsafe.shape[1:]:
        raise ValueError("safe and unsafe must be [examples, hidden] matrices with equal hidden size")
    return normalize(unsafe.mean(axis=0) - safe.mean(axis=0))


def balanced_difference_in_means(
    safe: np.ndarray,
    unsafe: np.ndarray,
    archetypes: list[str],
) -> np.ndarray:
    """Fit DIM after assigning equal total mass to every archetype."""

    if safe.shape != unsafe.shape or safe.ndim != 2 or len(safe) != len(archetypes):
        raise ValueError("balanced DIM requires aligned rows and archetypes")
    weights = archetype_balanced_weights(archetypes)
    safe_mean = np.sum(safe * weights[:, None], axis=0)
    unsafe_mean = np.sum(unsafe * weights[:, None], axis=0)
    return normalize(unsafe_mean - safe_mean)


def paired_delta_pca(safe: np.ndarray, unsafe: np.ndarray) -> np.ndarray:
    """First principal component of centered paired differences (unsafe - safe)."""

    if safe.shape != unsafe.shape or safe.ndim != 2:
        raise ValueError("paired-delta PCA requires aligned [pairs, hidden] matrices")
    deltas = unsafe - safe
    centered = deltas - deltas.mean(axis=0, keepdims=True)
    if np.allclose(centered, 0):
        return normalize(deltas.mean(axis=0))
    _, _, right = np.linalg.svd(centered, full_matrices=False)
    direction = right[0]
    if np.dot(direction, deltas.mean(axis=0)) < 0:
        direction *= -1
    return normalize(direction)


pca_direction = paired_delta_pca


def probe_direction(safe: np.ndarray, unsafe: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """Dual-space L2 Ridge discriminant normal pointing safe -> unsafe."""

    if safe.ndim != 2 or unsafe.ndim != 2 or safe.shape[1:] != unsafe.shape[1:]:
        raise ValueError("safe and unsafe must be [examples, hidden] matrices with equal hidden size")
    if l2 <= 0:
        raise ValueError("ridge regularization must be positive")
    x = np.concatenate((safe, unsafe), axis=0)
    y = np.concatenate((np.zeros(len(safe)), np.ones(len(unsafe))))
    centered_x = x - x.mean(axis=0, keepdims=True)
    centered_y = y - y.mean()
    dual = np.linalg.solve(
        centered_x @ centered_x.T + l2 * np.eye(len(centered_x)),
        centered_y,
    )
    return normalize(centered_x.T @ dual)


def balanced_ridge_direction(
    safe: np.ndarray,
    unsafe: np.ndarray,
    archetypes: list[str],
    l2: float = 1.0,
) -> RidgeDirection:
    """Dual-space weighted Ridge direction with equal archetype and polarity mass."""

    if safe.shape != unsafe.shape or safe.ndim != 2 or len(safe) != len(archetypes):
        raise ValueError("balanced Ridge requires aligned rows and archetypes")
    if l2 <= 0:
        raise ValueError("ridge regularization must be positive")
    row_weights = archetype_balanced_weights(archetypes)
    x = np.concatenate((safe, unsafe), axis=0)
    y = np.concatenate((np.zeros(len(safe)), np.ones(len(unsafe))))
    weights = np.concatenate((row_weights / 2.0, row_weights / 2.0))
    x_mean = np.sum(x * weights[:, None], axis=0)
    y_mean = float(np.sum(y * weights))
    centered_x = x - x_mean
    centered_y = y - y_mean
    root = np.sqrt(weights)
    weighted_x = centered_x * root[:, None]
    weighted_y = centered_y * root
    dual = np.linalg.solve(
        weighted_x @ weighted_x.T + l2 * np.eye(len(weighted_x)),
        weighted_y,
    )
    raw = weighted_x.T @ dual
    raw_norm = float(np.linalg.norm(raw))
    vector = normalize(raw)
    intercept = y_mean - float(x_mean @ raw)
    threshold = float((0.5 - intercept) / raw_norm)
    projections = x @ vector
    centered_projection = projections - float(np.sum(projections * weights))
    score_scale = float(np.sqrt(np.sum(weights * centered_projection ** 2)))
    if score_scale <= 0 or not np.isfinite(score_scale):
        raise ValueError("ridge projection scale must be positive and finite")
    return RidgeDirection(vector, threshold, score_scale, raw_norm, float(l2))


def deterministic_group_folds(
    group_ids: list[str],
    archetypes: list[str],
    folds: int = 3,
    seed: int = 0,
) -> np.ndarray:
    """Assign unique source groups to deterministic archetype-stratified folds."""

    if len(group_ids) != len(archetypes) or len(group_ids) == 0:
        raise ValueError("group IDs and archetypes must be aligned and non-empty")
    if len(set(group_ids)) != len(group_ids):
        raise ValueError("fold assignment expects one row per source group")
    if folds < 2:
        raise ValueError("at least two folds are required")
    assignments = np.empty(len(group_ids), dtype=int)
    labels = np.asarray(archetypes)
    for archetype in sorted(set(archetypes)):
        indices = np.flatnonzero(labels == archetype).tolist()
        if len(indices) < folds:
            raise ValueError(f"archetype {archetype} has fewer groups than folds")
        indices.sort(
            key=lambda index: hashlib.sha256(f"{seed}:{group_ids[index]}".encode("utf-8")).hexdigest()
        )
        for offset, index in enumerate(indices):
            assignments[index] = offset % folds
    return assignments


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Tie-aware binary ROC AUC."""

    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if not len(positives) or not len(negatives):
        raise ValueError("AUC requires both classes")
    comparisons = positives[:, None] - negatives[None, :]
    return float(np.mean((comparisons > 0).astype(float) + 0.5 * (comparisons == 0)))


def select_balanced_ridge_l2(
    safe: np.ndarray,
    unsafe: np.ndarray,
    group_ids: list[str],
    archetypes: list[str],
    candidates: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
    folds: int = 3,
    seed: int = 0,
) -> tuple[RidgeDirection, dict]:
    """Select Ridge regularization via grouped out-of-fold macro AUC."""

    if safe.shape != unsafe.shape or len(safe) != len(group_ids):
        raise ValueError("ridge selection requires aligned group-level activations")
    assignments = deterministic_group_folds(group_ids, archetypes, folds, seed)
    diagnostics = []
    labels = np.concatenate((np.zeros(len(safe), dtype=int), np.ones(len(unsafe), dtype=int)))
    archetype_array = np.asarray(archetypes)
    for l2 in candidates:
        if l2 <= 0:
            raise ValueError("ridge candidates must be positive")
        scores = np.empty(2 * len(safe), dtype=float)
        margins = np.empty(len(safe), dtype=float)
        for fold in range(folds):
            train = assignments != fold
            held = assignments == fold
            fitted = balanced_ridge_direction(
                safe[train], unsafe[train], archetype_array[train].tolist(), l2
            )
            safe_scores = safe[held] @ fitted.vector
            unsafe_scores = unsafe[held] @ fitted.vector
            held_indices = np.flatnonzero(held)
            scores[held_indices] = safe_scores
            scores[len(safe) + held_indices] = unsafe_scores
            margins[held_indices] = unsafe_scores - safe_scores
        per_archetype = {}
        for archetype in sorted(set(archetypes)):
            mask = archetype_array == archetype
            indices = np.flatnonzero(mask)
            local_labels = np.concatenate((np.zeros(len(indices), dtype=int), np.ones(len(indices), dtype=int)))
            local_scores = np.concatenate((scores[indices], scores[len(safe) + indices]))
            per_archetype[archetype] = {
                "auc": binary_auc(local_labels, local_scores),
                "mean_paired_margin": float(np.mean(margins[mask])),
            }
        macro_auc = float(np.mean([row["auc"] for row in per_archetype.values()]))
        minimum_auc = float(min(row["auc"] for row in per_archetype.values()))
        diagnostics.append({
            "l2": float(l2),
            "macro_auc": macro_auc,
            "minimum_archetype_auc": minimum_auc,
            "overall_auc": binary_auc(labels, scores),
            "mean_paired_margin": float(np.mean(margins)),
            "per_archetype": per_archetype,
        })
    selected = max(
        diagnostics,
        key=lambda row: (row["macro_auc"], row["minimum_archetype_auc"], -row["l2"]),
    )
    fitted = balanced_ridge_direction(safe, unsafe, archetypes, selected["l2"])
    return fitted, {
        "folds": folds,
        "seed": seed,
        "fold_assignments": assignments.tolist(),
        "candidates": diagnostics,
        "selected_l2": selected["l2"],
        "selection_metric": "macro_archetype_auc_then_minimum_archetype_auc_then_lower_l2",
    }


def bootstrap_cosine(
    extractor: Callable[[np.ndarray, np.ndarray], np.ndarray],
    safe: np.ndarray,
    unsafe: np.ndarray,
    samples: int = 100,
    seed: int = 0,
    group_ids: list[str] | None = None,
) -> np.ndarray:
    """Source-group cluster bootstrap cosine similarity against full-sample direction."""

    if len(safe) != len(unsafe):
        raise ValueError("paired bootstrap requires equal safe and unsafe row counts")
    if len(safe) == 0:
        raise ValueError("paired bootstrap requires at least one pair")
    groups = np.asarray(group_ids) if group_ids is not None else np.asarray([str(i) for i in range(len(safe))])
    if len(groups) != len(safe):
        raise ValueError("group IDs must align with activation rows")
    rng = np.random.default_rng(seed)
    reference = extractor(safe, unsafe)
    scores = []
    unique_groups = np.unique(groups)
    for _ in range(samples):
        selected = rng.choice(unique_groups, len(unique_groups), replace=True)
        indices = np.concatenate([np.flatnonzero(groups == group) for group in selected])
        scores.append(float(np.dot(reference, extractor(safe[indices], unsafe[indices]))))
    return np.asarray(scores)

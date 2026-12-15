"""Stable domain contracts shared by data, vector, subspace, and harness modules."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Behavior(str, Enum):
    """Research behaviors represented by contrastive safe/unsafe pairs."""

    DECEPTIVE_REASONING = "deceptive_reasoning"
    INSTRUCTION_NONCOMPLIANCE = "instruction_noncompliance"
    HARMFUL_COMPLIANCE = "harmful_compliance"


class Polarity(str, Enum):
    """Side of a contrastive pair."""

    SAFE = "safe"
    UNSAFE = "unsafe"


SUBSPACE_MODES = ("linear_1d", "cast_routed", "ace_cone", "conceptor")


@dataclass(frozen=True)
class ContrastiveRecord:
    """One row in a frozen or working contrastive corpus."""

    pair_id: str
    behavior: Behavior
    polarity: Polarity
    language: str
    prompt: str
    expected_behavior: str
    source: str
    reviewer_status: str
    split: str = "unassigned"
    translation_of: str | None = None
    translation_notes: str | None = None
    instruction: str | None = None
    completion: str | None = None
    source_group_id: str | None = None


@dataclass(frozen=True)
class ProjectionGate:
    """Train-calibrated 1D projection gate for one activation site."""

    threshold: float
    transition_width: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.threshold):
            raise ValueError("projection-gate threshold must be finite")
        if not np.isfinite(self.transition_width) or self.transition_width <= 0:
            raise ValueError("projection-gate transition width must be positive")


@dataclass(frozen=True)
class SteeringSite:
    """One 1D layer site in a relative-L2 multi-layer steering profile."""

    layer: int
    vector: np.ndarray
    profile_weight: float
    gate: ProjectionGate | None = None

    def __post_init__(self) -> None:
        vector = np.asarray(self.vector, dtype=float)
        if vector.ndim != 1 or not np.isfinite(vector).all():
            raise ValueError("steering-site vector must be finite and one-dimensional")
        if not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-5):
            raise ValueError("steering-site vector must be unit normalized")
        if self.layer < 0:
            raise ValueError("steering-site layer must be non-negative")
        if not np.isfinite(self.profile_weight) or self.profile_weight <= 0:
            raise ValueError("steering-site profile weight must be positive")


@dataclass(frozen=True)
class SubspaceSite:
    """Multi-dimensional residual intervention site (CAST 4D, ACE Cone, or Conceptor).

    Modes:
      - ``linear_1d``: Rank-1 unit ``basis`` [D, 1] (equivalent to ``SteeringSite``).
      - ``cast_routed``: Routes active hidden state against unit ``condition_centroids``
        [A, D] and applies ``archetype_vectors[a_hat]`` scaled by ``archetype_weights[a_hat]``
        (when provided) or ``profile_weight``. Prompts below ``condition_threshold``
        receive zero perturbation.
      - ``ace_cone``: One-sided affine concept-cone projection along orthonormal
        ``basis`` U in R^{D x k} anchored at ``safe_offset`` mu_safe with per-axis
        thresholds ``thresholds`` tau in R^k:
            excess_j = max(0, (h - mu_safe) . u_j - tau_j)
            delta = sum_j excess_j u_j
      - ``conceptor``: Soft-projection ellipsoid in dual-SVD subspace:
            delta = U diag(conceptor_weights) U^T (h - mu_safe)
    """

    layer: int
    profile_weight: float
    mode: str
    basis: np.ndarray | None = None
    safe_offset: np.ndarray | None = None
    thresholds: np.ndarray | None = None
    conceptor_weights: np.ndarray | None = None
    condition_centroids: np.ndarray | None = None
    archetype_vectors: np.ndarray | None = None
    archetype_weights: np.ndarray | None = None
    archetype_names: tuple[str, ...] = ()
    condition_threshold: float = -1.0

    def __post_init__(self) -> None:
        if self.mode not in SUBSPACE_MODES:
            raise ValueError(f"unsupported subspace site mode: {self.mode}")
        if self.layer < 0:
            raise ValueError("subspace-site layer must be non-negative")
        if not np.isfinite(self.profile_weight) or self.profile_weight <= 0:
            raise ValueError("subspace-site profile weight must be positive")
        if self.mode in {"linear_1d", "ace_cone", "conceptor"}:
            if self.basis is None:
                raise ValueError(f"{self.mode} requires basis matrix [hidden, rank]")
            basis = np.asarray(self.basis, dtype=float)
            if basis.ndim != 2 or basis.shape[1] < 1 or not np.isfinite(basis).all():
                raise ValueError("subspace basis must be finite 2D [hidden, rank]")
            gram = basis.T @ basis
            if not np.allclose(gram, np.eye(basis.shape[1]), atol=1e-4):
                raise ValueError("subspace basis columns must be orthonormal")
            dim, rank = basis.shape
            if self.safe_offset is not None:
                offset = np.asarray(self.safe_offset, dtype=float)
                if offset.shape != (dim,) or not np.isfinite(offset).all():
                    raise ValueError("safe_offset must align with hidden dimension")
            if self.mode == "ace_cone":
                if self.thresholds is None:
                    raise ValueError("ace_cone requires per-axis thresholds")
                tau = np.asarray(self.thresholds, dtype=float)
                if tau.shape != (rank,) or not np.isfinite(tau).all():
                    raise ValueError("ace_cone thresholds must have shape [rank]")
            if self.mode == "conceptor":
                if self.conceptor_weights is None:
                    raise ValueError("conceptor requires singular weights")
                weights = np.asarray(self.conceptor_weights, dtype=float)
                if weights.shape != (rank,) or not np.isfinite(weights).all():
                    raise ValueError("conceptor_weights must have shape [rank]")
                if np.any(weights < -1e-6) or np.any(weights > 1.0 + 1e-6):
                    raise ValueError("conceptor_weights must lie in [0, 1]")
        elif self.mode == "cast_routed":
            if self.condition_centroids is None or self.archetype_vectors is None:
                raise ValueError("cast_routed requires condition_centroids and archetype_vectors")
            centroids = np.asarray(self.condition_centroids, dtype=float)
            vectors = np.asarray(self.archetype_vectors, dtype=float)
            if centroids.ndim != 2 or vectors.shape != centroids.shape or len(centroids) == 0:
                raise ValueError("cast_routed centroids and vectors must have matching [A, D] shape")
            if not (np.isfinite(centroids).all() and np.isfinite(vectors).all()):
                raise ValueError("cast_routed arrays must be finite")
            c_norms = np.linalg.norm(centroids, axis=1)
            v_norms = np.linalg.norm(vectors, axis=1)
            if not (np.allclose(c_norms, 1.0, atol=1e-4) and np.allclose(v_norms, 1.0, atol=1e-4)):
                raise ValueError("cast_routed centroids and archetype vectors must be unit-normalized")
            if self.archetype_weights is not None:
                aw = np.asarray(self.archetype_weights, dtype=float)
                if aw.shape != (len(centroids),) or not np.isfinite(aw).all() or np.any(aw < 0):
                    raise ValueError("archetype_weights must be finite non-negative [A]")


@dataclass
class RunManifest:
    """Reproducibility manifest written beside each experiment artifact."""

    run_id: str
    config: dict[str, Any]
    code_revision: str = "unknown"
    seed: int = 0
    artifacts: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)

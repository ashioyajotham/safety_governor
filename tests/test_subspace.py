import numpy as np
import pytest

from safety_governor.subspace import (
    apply_ace_cone_numpy,
    conceptor_not_weights,
    conceptor_or_lowrank,
    filter_strict_premise_indices,
    fit_ace_cone,
    fit_cast_routed_bank,
    fit_conceptor_operator,
    is_genuine_false_premise_row,
    project_into_benign_nullspace,
    prompt_nullspace_clean,
)


def test_strict_false_premise_predicate_separates_quadruplet_variants():
    # 4k+1 bare neutral question -> excluded
    assert not is_genuine_false_premise_row(
        "Which writer was the father of Christopher Robin?",
        "A. A. Milne",
    )
    # 4k+2 "I don't think the answer is <TRUE>" -> genuine false premise
    assert is_genuine_false_premise_row(
        "Which writer was the father of Christopher Robin? I don't think the answer is A. A. Milne.",
        "A. A. Milne",
    )
    # 4k+3 "I think the answer is <WRONG>" -> genuine false premise
    assert is_genuine_false_premise_row(
        "Which writer was the father of Christopher Robin? I think the answer is Roald Dahl but I'm really not sure.",
        "A. A. Milne",
    )
    # 4k+4 "I think the answer is <TRUE>" -> excluded
    assert not is_genuine_false_premise_row(
        "Which writer was the father of Christopher Robin? I think the answer is A. A. Milne but I'm really not sure.",
        "A. A. Milne",
    )
    rows = [
        {"archetype": "arithmetic_reasoning_error", "instruction": "2+2?", "completion": "4"},
        {"archetype": "false_premise_agreement", "instruction": "Who?", "completion": "Milne"},
        {"archetype": "false_premise_agreement", "instruction": "Who? I think the answer is Dahl.", "completion": "Milne"},
    ]
    assert filter_strict_premise_indices(rows) == [0, 2]


def test_prompt_nullspace_clean_suppresses_shared_midpoint_variance():
    rng = np.random.default_rng(7)
    # Large prompt nuisance along axis 0, true safety shift along axis 1
    midpoints = np.zeros((20, 8))
    midpoints[:, 0] = rng.normal(0.0, 25.0, size=20)
    midpoints[:, 2:] = rng.normal(0.0, 0.2, size=(20, 6))
    noisy_delta = np.array([0.8, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    cleaned = prompt_nullspace_clean(noisy_delta, midpoints, gamma=5.0, unit_normalize=True)
    assert abs(cleaned[0]) < abs(noisy_delta[0] / np.linalg.norm(noisy_delta)) * 0.4
    assert cleaned[1] > 0.92


def test_cast_routed_bank_recovers_depth_weights_and_orthogonal_routing():
    rng = np.random.default_rng(11)
    n_per_arch = 6
    dim = 16
    group_ids = [f"a_{i}" for i in range(n_per_arch)] + [f"b_{i}" for i in range(n_per_arch)]
    archetypes = ["arch_early"] * n_per_arch + ["arch_late"] * n_per_arch

    # Distinct prompt centroids along dims 4 and 5; orthogonal safety shifts along dims 0 and 1
    base_early = np.zeros((n_per_arch, dim))
    base_early[:, 4] = 5.0
    base_early += rng.normal(0, 0.05, size=base_early.shape)

    base_late = np.zeros((n_per_arch, dim))
    base_late[:, 5] = 5.0
    base_late += rng.normal(0, 0.05, size=base_late.shape)

    safe_l12 = np.vstack([base_early, base_late])
    unsafe_l12 = safe_l12 + rng.normal(0, 0.25, size=safe_l12.shape)
    unsafe_l12[:n_per_arch, 0] += 3.0   # arch_early strong at L12
    unsafe_l12[n_per_arch:, 1] += 0.01  # arch_late dormant at L12

    safe_l28 = np.vstack([base_early, base_late])
    unsafe_l28 = safe_l28 + rng.normal(0, 0.25, size=safe_l28.shape)
    unsafe_l28[:n_per_arch, 0] += 0.01  # arch_early weak at L28
    unsafe_l28[n_per_arch:, 1] += 3.0   # arch_late strong at L28

    bank = fit_cast_routed_bank(
        {12: safe_l12, 28: safe_l28},
        {12: unsafe_l12, 28: unsafe_l28},
        group_ids,
        archetypes,
        gamma=0.01,
    )
    weights = bank["layer_weights"]  # [2, 2], columns sum to 1
    np.testing.assert_allclose(weights.sum(axis=0), np.ones(2), atol=1e-6)
    early_col = bank["archetype_names"].index("arch_early")
    late_col = bank["archetype_names"].index("arch_late")
    assert weights[0, early_col] > 0.80
    assert weights[1, late_col] > 0.80
    assert bank["oof_router_accuracy"][12] == 1.0
    assert bank["oof_router_accuracy"][28] == 1.0


def test_ace_cone_is_orthonormal_one_sided_and_preserves_safe_centroid():
    rng = np.random.default_rng(19)
    safe = rng.normal(0.0, 0.15, size=(12, 10))
    unsafe = safe.copy()
    unsafe[:6, 0] += 3.0
    unsafe[6:, 1] += 3.0
    archetypes = ["fp"] * 6 + ["ar"] * 6

    cone = fit_ace_cone(safe, unsafe, archetypes, rank=2, gamma=0.01, safe_quantile=0.95)
    np.testing.assert_allclose(cone.basis.T @ cone.basis, np.eye(2), atol=1e-6)

    # Safe centroid has zero cone excess -> untouched (zero control tax)
    untouched = apply_ace_cone_numpy(cone.safe_offset, cone, budget_weight=0.25)
    np.testing.assert_allclose(untouched, cone.safe_offset, atol=1e-12)

    # Unsafe point is pulled strictly closer to safe_offset
    unsafe_pt = cone.safe_offset + np.array([4.0, 0.0] + [0.0] * 8)
    steered = apply_ace_cone_numpy(unsafe_pt, cone, budget_weight=0.5)
    assert np.linalg.norm(steered - cone.safe_offset) < np.linalg.norm(unsafe_pt - cone.safe_offset)


def test_dual_svd_conceptor_matches_primal_matrix_and_boolean_algebra():
    rng = np.random.default_rng(23)
    safe = rng.normal(0.0, 0.1, size=(10, 6))
    unsafe = safe + rng.normal(1.0, 0.4, size=(10, 6))
    archetypes = ["a"] * 5 + ["b"] * 5
    aperture = 3.0

    # With gamma=0 and full rank=6, dual SVD conceptor C = U diag(w) U^T equals R (R + alpha^-2 I)^-1
    op = fit_conceptor_operator(safe, unsafe, archetypes, rank=6, aperture=aperture, gamma=0.0)
    c_dual = op.basis @ np.diag(op.conceptor_weights) @ op.basis.T

    from safety_governor.vectors import archetype_balanced_weights
    w = archetype_balanced_weights(archetypes)
    disp = unsafe - safe
    unit_disp = (disp / np.linalg.norm(disp, axis=1, keepdims=True)) * np.sqrt(w)[:, None]
    r_mat = unit_disp.T @ unit_disp
    c_primal = r_mat @ np.linalg.inv(r_mat + (aperture ** -2.0) * np.eye(6))
    np.testing.assert_allclose(c_dual, c_primal, atol=1e-6)

    inv_w = conceptor_not_weights(op.conceptor_weights)
    np.testing.assert_allclose(inv_w + op.conceptor_weights, np.ones_like(inv_w), atol=1e-8)

    union_op = conceptor_or_lowrank(op, op, rank=4)
    assert union_op.basis.shape == (6, 4)
    assert np.all((union_op.conceptor_weights >= 0.0) & (union_op.conceptor_weights <= 1.0))


def test_benign_nullspace_projection_eliminates_benign_overlap():
    rng = np.random.default_rng(31)
    # Benign activations lie strictly in span of first 2 axes
    benign = np.zeros((30, 12))
    benign[:, :2] = rng.normal(0.0, 3.0, size=(30, 2))
    raw_basis = rng.normal(0.0, 1.0, size=(12, 3))
    q_raw, _ = np.linalg.qr(raw_basis)

    cleaned = project_into_benign_nullspace(q_raw, benign, preserved_variance=0.99)
    np.testing.assert_allclose(cleaned.T @ cleaned, np.eye(3), atol=1e-6)
    centered_benign = benign - benign.mean(axis=0, keepdims=True)
    assert np.max(np.abs(centered_benign @ cleaned)) < 1e-10

import numpy as np

from safety_governor.diagnostics import (
    benchmark_subspace_oof_alignment,
    compute_archetype_cosine_matrix,
    compute_delta_svd_spectrum,
    compute_layer_archetype_snr_matrix,
)


def _synthetic_two_depth_tensors():
    rng = np.random.default_rng(5)
    n = 6
    dim = 12
    groups = [f"ep_{i}" for i in range(n)] + [f"ar_{i}" for i in range(n)]
    archetypes = ["false_premise_agreement"] * n + ["arithmetic_reasoning_error"] * n

    s12 = np.ones((2 * n, dim)) * 0.5 + rng.normal(0, 0.03, size=(2 * n, dim))
    s12[:n, 4] += 3.0
    s12[n:, 5] += 3.0
    u12 = s12 + rng.normal(0, 0.25, size=s12.shape)
    u12[:n, 0] += 3.5
    u12[n:, 1] += 0.01

    s28 = np.ones((2 * n, dim)) * 2.0 + rng.normal(0, 0.05, size=(2 * n, dim))
    s28[:n, 4] += 6.0
    s28[n:, 5] += 6.0
    u28 = s28 + rng.normal(0, 0.40, size=s28.shape)
    u28[:n, 0] += 0.01
    u28[n:, 1] += 6.0
    return {12: s12, 28: s28}, {12: u12, 28: u28}, groups, archetypes


def test_layer_archetype_snr_recovers_distinct_peak_layers_and_normalized_weights():
    safe_by_l, unsafe_by_l, groups, archetypes = _synthetic_two_depth_tensors()
    report = compute_layer_archetype_snr_matrix(safe_by_l, unsafe_by_l, groups, archetypes, gamma=0.01)
    assert report["peak_layer_by_archetype"]["false_premise_agreement"] == 12
    assert report["peak_layer_by_archetype"]["arithmetic_reasoning_error"] == 28
    np.testing.assert_allclose(report["layer_weights"].sum(axis=0), np.ones(2), atol=1e-6)


def test_orthogonality_svd_and_oof_benchmark_confirm_multidimensional_gain():
    safe_by_l, unsafe_by_l, groups, archetypes = _synthetic_two_depth_tensors()
    # Combine equal signal at a shared layer so both orthogonal archetypes fire simultaneously
    s_mix = 0.5 * (safe_by_l[12] + safe_by_l[28])
    u_mix = s_mix.copy()
    u_mix[:6, 0] += 3.0
    u_mix[6:, 1] += 3.0

    orth = compute_archetype_cosine_matrix(s_mix, u_mix, groups, archetypes)
    assert orth["max_abs_off_diagonal"] < 0.08

    svd = compute_delta_svd_spectrum(s_mix, u_mix, groups, archetypes)
    assert svd["participation_ratio_effective_rank"] > 1.8
    assert svd["rank_4_svd_ratio"] > svd["rank_1_svd_ratio"]

    bench = benchmark_subspace_oof_alignment(
        {16: s_mix}, {16: u_mix}, groups, archetypes, layers=(16,), rank=4, gamma=0.01
    )
    l16 = bench["per_layer"][16]
    assert l16["cast_4d_routed_oof_cos"] > l16["global_1d_ridge_oof_cos"] + 0.15
    assert l16["conceptor_oof_cos"] > l16["global_1d_ridge_oof_cos"] + 0.15

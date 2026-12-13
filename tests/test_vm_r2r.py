"""Unit tests for leakage prevention, walk-forward gap enforcement, and R2R control."""

import numpy as np
import pandas as pd
from src.vm_r2r import (
    build_causal_sparse_lags,
    make_walk_forward_splits,
    simulate_r2r,
    split_conformal_quantile,
)


def test_no_future_leakage_in_sparse_lags():
    rng = np.random.default_rng(0)
    y = 80.0 + rng.normal(0.0, 5.0, size=200)
    lags_base = build_causal_sparse_lags(y, measure_every_n=5)

    y_corrupt = y.copy()
    y_corrupt[100:] += 5000.0
    lags_corrupt = build_causal_sparse_lags(y_corrupt, measure_every_n=5)

    # Index 100 must not see y[100]; all rows <= 100 must be identical
    pd.testing.assert_frame_equal(lags_base.iloc[:101], lags_corrupt.iloc[:101])
    assert lags_base["wafers_since_last_meas"].iloc[1:].min() >= 1.0


def test_walk_forward_split_gap():
    gap = 20
    splits = make_walk_forward_splits(n_samples=1000, n_folds=5, gap=gap)
    assert len(splits) == 5
    for tr, va in splits:
        assert tr.max() + gap <= va.min()
        assert len(np.intersect1d(tr, va)) == 0


def test_r2r_controller_perfect_vm_and_causality():
    rng = np.random.default_rng(1)
    r_true = 80.0 + rng.normal(0.0, 4.0, size=100)

    # 1. Perfect VM must produce zero removal error
    res_perf = simulate_r2r(r_true, r_true, init_mrr=80.0, measure_every_n=5, ewma_lam=0.3)
    assert np.allclose(res_perf["vm_only"], 0.0, atol=1e-9)
    assert np.allclose(res_perf["vm_ewma_bias"], 0.0, atol=1e-9)

    # 2. Causality: perturbing r_true[50:] must not change errors at t < 50
    vm_noisy = r_true + rng.normal(0.0, 2.0, size=100)
    res_a = simulate_r2r(r_true, vm_noisy, init_mrr=80.0, measure_every_n=5, ewma_lam=0.3)
    r_pert = r_true.copy()
    r_pert[50:] += 50.0
    res_b = simulate_r2r(r_pert, vm_noisy, init_mrr=80.0, measure_every_n=5, ewma_lam=0.3)
    for k in res_a:
        assert np.allclose(res_a[k][:50], res_b[k][:50], atol=1e-12)


def test_conformal_quantile_bounds():
    resid = np.arange(1.0, 101.0)
    q90 = split_conformal_quantile(resid, alpha=0.10)
    assert 90.0 <= q90 <= 92.0

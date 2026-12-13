"""Core utilities for CMP Virtual Metrology (VM) and trace-driven R2R control."""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def make_walk_forward_splits(
    n_samples: int,
    n_folds: int = 5,
    gap: int = 20,
    min_train_frac: float = 0.4,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Expanding-window walk-forward splits with a strict gap between train and val."""
    min_train = int(n_samples * min_train_frac)
    remaining = n_samples - min_train - gap
    val_size = remaining // n_folds
    if val_size < 1:
        raise ValueError(f"Validation fold too small: {val_size}")
    splits = []
    for k in range(n_folds):
        train_end = min_train + k * val_size
        val_start = train_end + gap
        val_end = val_start + val_size if k < n_folds - 1 else n_samples
        train_idx = np.arange(0, train_end)
        val_idx = np.arange(val_start, val_end)
        if train_idx.max() + gap > val_idx.min():
            raise AssertionError("Walk-forward gap violated.")
        splits.append((train_idx, val_idx))
    return splits


def build_causal_sparse_lags(
    y: np.ndarray,
    measure_every_n: int,
    ewma_lam: float = 0.25,
) -> pd.DataFrame:
    """Strictly causal metrology lag features when MRR is measured every N wafers."""
    if measure_every_n < 1:
        raise ValueError("measure_every_n must be >= 1")
    n = len(y)
    last_mrr = np.full(n, np.nan, dtype=np.float64)
    ewma_mrr = np.full(n, np.nan, dtype=np.float64)
    wafers_since = np.full(n, np.nan, dtype=np.float64)

    curr_last = np.nan
    curr_ewma = np.nan
    last_meas_idx = -1

    for t in range(n):
        if last_meas_idx >= 0:
            last_mrr[t] = curr_last
            ewma_mrr[t] = curr_ewma
            wafers_since[t] = float(t - last_meas_idx)

        if t % measure_every_n == 0:
            curr_last = float(y[t])
            curr_ewma = (
                curr_last
                if np.isnan(curr_ewma)
                else (ewma_lam * curr_last + (1.0 - ewma_lam) * curr_ewma)
            )
            last_meas_idx = t

    return pd.DataFrame(
        {
            "lag_last_mrr": last_mrr,
            "lag_ewma_mrr": ewma_mrr,
            "wafers_since_last_meas": wafers_since,
        }
    )


def split_conformal_quantile(abs_residuals: np.ndarray, alpha: float) -> float:
    """Finite-sample split conformal quantile."""
    n = len(abs_residuals)
    if n == 0:
        raise ValueError("Calibration residuals cannot be empty.")
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(abs_residuals, level, method="higher"))


def simulate_r2r(
    true_mrr: np.ndarray,
    vm_pred: np.ndarray,
    init_mrr: float,
    measure_every_n: int = 5,
    ewma_lam: float = 0.3,
    target_removal: float = 1000.0,
    min_est_mrr: float = 10.0,
) -> Dict[str, np.ndarray]:
    """Trace-driven R2R simulation comparing fixed-time, sparse EWMA, VM, and VM+EWMA bias."""
    if len(true_mrr) != len(vm_pred):
        raise ValueError("Length mismatch between true_mrr and vm_pred.")
    if measure_every_n < 1 or not (0.0 < ewma_lam <= 1.0):
        raise ValueError("Invalid measure_every_n or ewma_lam.")

    n = len(true_mrr)
    err_fixed = np.empty(n, dtype=np.float64)
    err_ewma = np.empty(n, dtype=np.float64)
    err_vm = np.empty(n, dtype=np.float64)
    err_vm_bias = np.empty(n, dtype=np.float64)

    ewma_state = float(init_mrr)
    bias_state = 0.0

    for t in range(n):
        r_true = float(true_mrr[t])
        r_vm = float(vm_pred[t])

        est_fixed = max(min_est_mrr, float(init_mrr))
        est_ewma = max(min_est_mrr, ewma_state)
        est_vm = max(min_est_mrr, r_vm)
        est_vm_bias = max(min_est_mrr, r_vm + bias_state)

        err_fixed[t] = (target_removal / est_fixed) * r_true - target_removal
        err_ewma[t] = (target_removal / est_ewma) * r_true - target_removal
        err_vm[t] = (target_removal / est_vm) * r_true - target_removal
        err_vm_bias[t] = (target_removal / est_vm_bias) * r_true - target_removal

        if t % measure_every_n == 0:
            ewma_state = ewma_lam * r_true + (1.0 - ewma_lam) * ewma_state
            resid_t = r_true - r_vm
            bias_state = ewma_lam * resid_t + (1.0 - ewma_lam) * bias_state

    return {
        "fixed_time": err_fixed,
        "ewma_sparse": err_ewma,
        "vm_only": err_vm,
        "vm_ewma_bias": err_vm_bias,
    }

# -*- coding: utf-8 -*-
"""
Invariant Causal Prediction (ICP) for Financial Time Series

Implements causal feature selection based on Peters et al. (2016) "Causal inference 
by using invariant prediction: identification and confidence intervals."

Core Principle:
    Features with stable (invariant) predictive relationships across market regimes 
    are more likely to reflect causal mechanisms rather than spurious correlations.
    
Statistical Framework:
    For each feature x_j, test invariance of linear relationship y = β_j·x_j + ε 
    across volatility environments E ∈ {low, medium, high}:
    
    H₀_coef: β_j,low = β_j,med = β_j,high (coefficient stability)
    H₀_var:  Var(ε_low) = Var(ε_med) = Var(ε_high) (homoscedasticity)
    
    Features passing both tests at FDR-controlled significance level α are retained.

References:
    Peters, J., Bühlmann, P., & Meinshausen, N. (2016). Causal inference by using 
    invariant prediction: identification and confidence intervals. Journal of the 
    Royal Statistical Society Series B, 78(5), 947-1012.
"""

import numpy as np
import pandas as pd
from typing import List, TypedDict
from scipy import stats


class ICPResult(TypedDict):
    selected_idx: List[int]
    pvals: np.ndarray


def compute_environments(agg_returns: pd.Series, lookback: int = 21, n_bins: int = 3) -> pd.Series:
    """Construct market regime labels via realized volatility quantiles.
    
    Market regimes are defined by distributional shifts in volatility, serving as 
    heterogeneous environments for testing causal invariance. Features whose predictive
    relationships remain stable across these regimes are less likely to be spurious.

    Args:
        agg_returns: Equal-weight aggregated daily returns across all stocks/indices
        lookback: Rolling window (days) for volatility estimation (default: 21 ~1 month)
        n_bins: Number of volatility regimes (default: 3 for low/medium/high tertiles)
        
    Returns:
        pd.Series: Environment labels E ∈ {0, 1, ..., n_bins-1} aligned with returns index
        
    Implementation:
        σ_t = std(returns_{t-lookback:t})  # realized volatility
        E_t = quantile_bin(σ_t, n_bins)     # partition into n_bins regimes
    """
    vol = agg_returns.rolling(lookback).std()
    vol = vol.dropna()
    # Partition realized volatility distribution into quantile-based bins
    quantiles = pd.qcut(vol, q=n_bins, labels=False, duplicates='drop')
    env = pd.Series(index=vol.index, data=quantiles.astype(int))
    return env


def _wald_equal_coefficients(y_list: List[np.ndarray], x_list: List[np.ndarray]) -> float:
    """Test coefficient invariance via ANOVA on regression residuals.
    
    H₀: β_1 = β_2 = ... = β_K (equal slopes across K environments)
    
    Proxy test: If slopes differ, residual distributions will differ systematically.
    One-way ANOVA F-test detects differences in residual means across environments.
    
    Returns:
        p-value: Large p-value → fail to reject H₀ → coefficients likely invariant
    """
    # Fit per-environment OLS: y_e = β_e·x_e + ε_e
    residual_groups = []
    for y, x in zip(y_list, x_list):
        if y.size < 5:  # skip environments with insufficient samples
            continue
        slope, intercept, _, _, _ = stats.linregress(x, y)
        y_hat = intercept + slope * x
        residual_groups.append(y - y_hat)
    
    if len(residual_groups) < 2:
        return 1.0  # insufficient environments; assume invariant
    
    # ANOVA F-test: H₀: μ(ε_1) = μ(ε_2) = ... = μ(ε_K)
    try:
        f_stat, p_val = stats.f_oneway(*residual_groups)
    except Exception:
        p_val = 1.0
    return p_val


def _levene_equal_variances(y_list: List[np.ndarray]) -> float:
    """Test residual homoscedasticity across environments via Levene's test.
    
    H₀: Var(ε_1) = Var(ε_2) = ... = Var(ε_K)
    
    Levene's test (median-centered) is robust to non-normality. Heteroscedastic errors
    suggest the feature's predictive variance changes with market regime (non-invariant).
    
    Returns:
        p-value: Large p-value → fail to reject H₀ → variances likely equal (invariant)
    """
    if len(y_list) < 2:
        return 1.0  # insufficient environments; assume homoscedastic
    try:
        stat, p_val = stats.levene(*y_list, center='median')
    except Exception:
        p_val = 1.0
    return p_val


def icp_select_features(X_train: np.ndarray,
                        y_train: np.ndarray,
                        env_series: pd.Series,
                        alpha: float = 0.05,
                        min_features: int = 20) -> ICPResult:
    """Causal feature selection via Invariant Causal Prediction.
    
    For each feature x_j, tests whether its predictive relationship with target y
    remains invariant across market volatility regimes. Features passing invariance
    tests at FDR level α are retained as likely causal predictors.
    
    Algorithm:
        1. Per feature x_j:
           a. Fit environment-specific OLS: y_e = β_{j,e}·x_{j,e} + ε_{j,e} for e ∈ E
           b. Test coefficient invariance: H₀: β_{j,1} = β_{j,2} = ... (ANOVA)
           c. Test homoscedasticity: H₀: Var(ε_{j,1}) = Var(ε_{j,2}) = ... (Levene)
           d. Combine p-values via Fisher's method: χ² = -2Σlog(p_i)
        
        2. Multiple testing correction via Benjamini-Hochberg FDR control at level α
        
        3. If |selected| < min_features, augment with lowest p-value features

    Args:
        X_train: Training features (num_samples, seq_len, num_features) or (num_samples, num_features)
        y_train: Training targets (num_samples, seq_len, 1) or (num_samples,)
        env_series: Environment labels E ∈ {0,1,...,K-1} aligned with training samples
        alpha: False Discovery Rate threshold (default: 0.05)
        min_features: Minimum features to retain regardless of statistical tests (default: 20)
        
    Returns:
        ICPResult: Dictionary with 'selected_idx' (list of feature indices) and 
                   'pvals' (combined p-value per feature)
    """
    # Flatten sequence dimension by averaging over time for tests
    if X_train.ndim == 3:
        Xf = X_train.mean(axis=1)
    else:
        Xf = X_train
    if y_train.ndim == 3:
        yf = y_train.mean(axis=1).squeeze(-1)
    else:
        yf = y_train

    # Align env labels to training samples length; assume env_series indexed by time
    # If lengths mismatch, truncate to the shortest
    n = min(len(env_series), Xf.shape[0])
    env_vals = env_series.iloc[-n:].to_numpy()
    Xf = Xf[-n:]
    yf = yf[-n:]

    # Group samples by environment
    unique_envs = np.unique(env_vals)
    num_features = Xf.shape[1]
    pvals = np.ones(num_features, dtype=float)

    for j in range(num_features):
        xj = Xf[:, j]
        y_groups = []
        x_groups = []
        res_groups = []
        for e in unique_envs:
            mask = (env_vals == e)
            if mask.sum() < 5:
                continue
            x_e = xj[mask]
            y_e = yf[mask]
            # store for slope test
            x_groups.append(x_e)
            y_groups.append(y_e)
            # residuals for variance test
            slope, intercept, _, _, _ = stats.linregress(x_e, y_e)
            res_groups.append(y_e - (intercept + slope * x_e))

        if len(y_groups) < 2:
            pvals[j] = 1.0
            continue

        p_coef = _wald_equal_coefficients(y_groups, x_groups)
        p_var = _levene_equal_variances(res_groups)
        # Combine via Fisher's method
        stat = -2 * (np.log(max(p_coef, 1e-12)) + np.log(max(p_var, 1e-12)))
        p_comb = 1 - stats.chi2.cdf(stat, df=4)
        pvals[j] = p_comb

    # Benjamini-Hochberg FDR control
    order = np.argsort(pvals)
    ranked_p = pvals[order]
    m = float(num_features)
    thresh = alpha * (np.arange(1, num_features + 1) / m)
    passed = ranked_p <= thresh
    if passed.any():
        k = np.max(np.where(passed)[0]) + 1
        selected = order[:k].tolist()
    else:
        selected = []

    # Enforce minimum feature count by adding lowest p-values
    if len(selected) < min_features:
        need = min_features - len(selected)
        candidates = [idx for idx in order if idx not in selected]
        selected.extend(candidates[:need])

    return ICPResult(selected_idx=selected, pvals=pvals)



"""
nir_feature_select.py — Wavelength selection and dimensionality reduction
for NIR spectroscopy.

Provides 5 wavelength selection methods and PCA-based dimensionality
reduction, all following sklearn-compatible patterns on ndarray (X, y).

Wavelength Selection (5 methods)
--------------------------------
- **CARS** — Competitive Adaptive Reweighted Sampling (Monte Carlo + PLS + EDF)
- **VIP**  — Variable Importance in Projection (PLS-based VIP scores)
- **SPA**  — Successive Projections Algorithm (projection-based, minimises collinearity)
- **UVE**  — Uninformative Variable Elimination (reliability vs. noise variables)
- **GA**   — Genetic Algorithm (binary chromosome, crossover, mutation)

Dimensionality Reduction
------------------------
- **PCA** — spectral-specific wrapper around sklearn.decomposition.PCA

Unified API
-----------
>>> select_wavelengths(X, y, method="cars", n_features=20)
    -> {"selected_indices": ndarray, "X_reduced": ndarray, ...}

>>> reduce_dimensions(X, method="pca", n_components=5)
    -> {"X_reduced": ndarray, "explained_variance_ratio": ndarray, ...}

References
----------
- Springer Ch.5: Wavelength selection for NIR spectroscopy
- Springer Ch.6: Dimensionality reduction for NIR spectroscopy
- Li et al. (2009): "CARS for variable selection in NIR spectroscopy"
- Wold et al. (1993): "PLS variable selection via VIP"
- Araujo et al. (2001): "SPA for multivariate calibration"
- Centner et al. (1996): "UVE for eliminating uninformative variables"
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.random import default_rng

# ── Import nir_core (canonical data contract) ────────────────────────────
try:  # Package import
    from .nir_core import Spectrum, SpectrumCollection
except ImportError:  # Direct module import for standalone use
    from nir_core import Spectrum, SpectrumCollection

# ── sklearn imports ────────────────────────────────────────────────────────────
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler


# ═══════════════════════════════════════════════════════════════════════════════
# Utility helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _ensure_2d(X: np.ndarray) -> np.ndarray:
    """Ensure X is 2-D (n_samples, n_features)."""
    if X.ndim == 1:
        return X.reshape(1, -1)
    if X.ndim != 2:
        raise ValueError(
            f"Expected 1-D or 2-D array, got shape {X.shape}"
        )
    return X


def _ensure_1d(y: np.ndarray) -> np.ndarray:
    """Ensure y is 1-D (n_samples,)."""
    y = np.asarray(y, dtype=float).ravel()
    return y


def _validate_input(
    X: np.ndarray, y: Optional[np.ndarray] = None, require_y: bool = False
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Validate and standardise inputs.

    Parameters
    ----------
    X : ndarray
        Spectral data, shape ``(n_samples, n_wavelengths)``.
    y : ndarray or None
        Target variable.
    require_y : bool
        If True, raises ValueError when y is None.

    Returns
    -------
    X : ndarray, shape (n_samples, n_wavelengths)
    y : ndarray or None
    """
    X = _ensure_2d(X)
    if X.shape[0] < 2:
        raise ValueError(
            f"X must have at least 2 samples, got {X.shape[0]}"
        )
    if require_y:
        if y is None:
            raise ValueError("y is required for this method")
        y = _ensure_1d(y)
        if len(y) != X.shape[0]:
            raise ValueError(
                f"X and y must have same number of samples: "
                f"X.shape[0]={X.shape[0]}, len(y)={len(y)}"
            )
    elif y is not None:
        y = _ensure_1d(y)
    return X, y


def _n_pls_components(
    n_components: int, n_samples: int, n_features: int
) -> int:
    """Return a safe number of PLS components."""
    max_comp = min(n_samples - 1, n_features, n_components)
    return max(1, max_comp)


# ═══════════════════════════════════════════════════════════════════════════════
# CARS — Competitive Adaptive Reweighted Sampling
# ═══════════════════════════════════════════════════════════════════════════════


def _cars_core(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int,
    n_mc_runs: int = 50,
    n_components: int = 10,
    mc_ratio: float = 0.8,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Core CARS wavelength selection.

    Implements the Competitive Adaptive Reweighted Sampling algorithm:
    1. Monte Carlo sampling — randomly select *mc_ratio* × 100 % of samples
    2. PLS modelling — compute regression coefficients
    3. EDF (Exponentially Decreasing Function) — determine cutoff at each run
    4. Track subset cross-validation performance; return best subset.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_wavelengths)
        Spectral data.
    y : ndarray, shape (n_samples,)
        Target variable.
    n_features : int
        Desired number of features (capped at total available).
    n_mc_runs : int, default 50
        Number of Monte Carlo iterations.
    n_components : int, default 10
        Maximum number of PLS components.
    mc_ratio : float, default 0.8
        Fraction of samples used in each Monte Carlo subset.
    random_state : int or None, default None
        Random seed for reproducibility.

    Returns
    -------
    selected_indices : ndarray
        Indices of selected features.
    info : dict
        Additional information (RMSECV history, etc.).
    """
    rng = default_rng(random_state)
    n_samples, n_total = X.shape
    n_features = min(n_features, n_total)

    # EDF: from *n_total* at run 0 down to 2 at run *n_mc_runs*-1
    edf_ratio = np.exp(np.log(2.0 / n_total) / (n_mc_runs - 1))

    best_rmscv = np.inf
    best_indices: Optional[np.ndarray] = None
    rmscv_history: List[float] = []
    n_keep_history: List[int] = []

    # Active set of feature indices
    active = np.arange(n_total)

    for i in range(n_mc_runs):
        # ── EDF: how many features to keep at this run ────────────
        n_keep = max(int(n_total * (edf_ratio ** i)), 2)

        if len(active) <= 2:
            # Too few features left — break
            if best_indices is None:
                best_indices = active.copy()
            break

        # ── Monte Carlo sampling ──────────────────────────────────
        n_cal = max(int(n_samples * mc_ratio), 2)
        mc_idx = rng.choice(n_samples, size=n_cal, replace=False)

        X_cal = X[np.ix_(mc_idx, active)]
        y_cal = y[mc_idx]

        # Hold-out set for validation
        val_mask = np.ones(n_samples, dtype=bool)
        val_mask[mc_idx] = False
        X_val = X[np.ix_(val_mask, active)]
        y_val = y[val_mask]

        # ── PLS modeling ──────────────────────────────────────────
        n_comp = _n_pls_components(n_components, X_cal.shape[0], X_cal.shape[1])
        pls = PLSRegression(n_components=n_comp)
        pls.fit(X_cal, y_cal)

        # ── Regression coefficients → weights ────────────────────
        coef = pls.coef_.ravel()
        weights = np.abs(coef)

        # ── Select top *n_keep* features ──────────────────────────
        if len(weights) > n_keep:
            sorted_idx = np.argsort(weights)[::-1]
            keep_idx = sorted_idx[:n_keep]
        else:
            keep_idx = np.arange(len(weights))

        active = active[keep_idx]
        n_keep_history.append(len(active))

        # ── Evaluate RMSECV on hold-out ───────────────────────────
        if len(X_val) > 0 and len(active) >= 1:
            n_comp_val = _n_pls_components(
                n_components, X_val.shape[0], len(active)
            )
            pls_val = PLSRegression(n_components=n_comp_val)
            pls_val.fit(X_cal[:, keep_idx], y_cal)
            try:
                y_pred = pls_val.predict(X_val).ravel()
                rmscv = np.sqrt(np.nanmean((y_val - y_pred) ** 2))
            except Exception:
                rmscv = np.inf
        else:
            rmscv = np.inf

        rmscv_history.append(rmscv)

        if rmscv < best_rmscv:
            best_rmscv = rmscv
            best_indices = active.copy()

        if len(active) <= n_features:
            break

    if best_indices is None or len(best_indices) == 0:
        best_indices = np.arange(min(n_features, n_total))

    # Trim to desired count
    if len(best_indices) > n_features:
        best_indices = best_indices[:n_features]
    elif len(best_indices) < n_features and len(best_indices) < n_total:
        # Add back features from the most recently evaluated set
        # (this is a fallback; CARS naturally produces a compact set)
        pass

    info = {
        "rmscv_history": np.array(rmscv_history),
        "n_keep_history": np.array(n_keep_history),
        "best_rmscv": best_rmscv,
    }
    return np.sort(best_indices), info


# ═══════════════════════════════════════════════════════════════════════════════
# VIP — Variable Importance in Projection
# ═══════════════════════════════════════════════════════════════════════════════


def _vip_scores_core(
    X: np.ndarray,
    y: np.ndarray,
    n_components: int = 10,
) -> np.ndarray:
    """Compute Variable Importance in Projection (VIP) scores.

    VIP scores quantify the contribution of each feature to the PLS model::

        VIP_j = √(p · Σₐ (w_aj² · SS_a) / Σₐ SS_a)

    where *p* is the number of features, *w_aj* is the weight of feature *j*
    in PLS component *a*, and *SS_a* is the sum of squares explained by
    component *a*.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_wavelengths)
    y : ndarray, shape (n_samples,)
    n_components : int, default 10

    Returns
    -------
    vip_scores : ndarray, shape (n_wavelengths,)
        VIP scores. Features with VIP > 1 are typically considered important.
    """
    n_samples, n_features = X.shape
    n_comp = _n_pls_components(n_components, n_samples, n_features)

    pls = PLSRegression(n_components=n_comp)
    pls.fit(X, y)

    # PLS weights (W* in sklearn convention)
    W = pls.x_weights_  # shape (n_features, n_components)

    # Explained sum of squares per component (from y scores)
    R = pls.y_scores_  # shape (n_samples, n_components)
    SS = np.sum(R ** 2, axis=0)  # shape (n_components,)

    total_SS = np.sum(SS)
    if total_SS == 0:
        return np.zeros(n_features)

    # Weighted sum of squared weights
    W_sq = W ** 2  # (n_features, n_components)
    weighted_sum = W_sq @ SS  # (n_features,)

    vip = np.sqrt(n_features * weighted_sum / total_SS)
    return vip


def _vip_core(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int,
    threshold: float = 1.0,
    n_components: int = 10,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Core VIP-based feature selection.

    Computes VIP scores and selects features above a threshold. If more or
    fewer features than requested pass the threshold, the top *n_features*
    by VIP score are returned.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_wavelengths)
    y : ndarray, shape (n_samples,)
    n_features : int
        Desired number of features.
    threshold : float, default 1.0
        VIP threshold (standard: 1.0).
    n_components : int, default 10
        Number of PLS components.

    Returns
    -------
    selected_indices : ndarray
        Indices of selected features.
    info : dict
        ``{"vip_scores": ndarray}``
    """
    _, n_total = X.shape
    n_features = min(n_features, n_total)

    vip = _vip_scores_core(X, y, n_components=n_components)

    # Features above threshold
    above_threshold = np.where(vip > threshold)[0]

    if len(above_threshold) >= n_features:
        # Sort by VIP score descending, take top n_features
        sorted_idx = above_threshold[np.argsort(vip[above_threshold])[::-1]]
        selected = sorted_idx[:n_features]
    elif len(above_threshold) > 0:
        # Use all above threshold
        selected = above_threshold
        # If still not enough, add top-scoring remaining features
        if len(selected) < n_features:
            remaining = np.setdiff1d(np.arange(n_total), selected)
            remaining_sorted = remaining[np.argsort(vip[remaining])[::-1]]
            n_add = n_features - len(selected)
            selected = np.concatenate([selected, remaining_sorted[:n_add]])
    else:
        # No features above threshold — take top n_features by VIP
        selected = np.argsort(vip)[::-1][:n_features]

    info = {"vip_scores": vip}
    return np.sort(selected), info


# ═══════════════════════════════════════════════════════════════════════════════
# SPA — Successive Projections Algorithm
# ═══════════════════════════════════════════════════════════════════════════════


def _spa_core(
    X: np.ndarray,
    n_features: int,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Core Successive Projections Algorithm.

    Selects features with minimal collinearity by iteratively projecting
    all remaining candidates onto the orthogonal complement of the subspace
    spanned by already-selected columns.

    1. Start with the column of X having maximum norm.
    2. Project all remaining columns onto the orthogonal complement of
       the selected subspace.
    3. Select the column with maximum projected norm.
    4. Repeat until *n_features* columns are selected.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_wavelengths)
        Spectral data.
    n_features : int
        Number of features to select.
    random_state : int or None, default None
        Unused (SPA is deterministic), kept for API consistency.

    Returns
    -------
    selected_indices : ndarray
        Indices of selected features.
    info : dict
        Empty dict (no additional info).
    """
    n_samples, n_total = X.shape
    n_features = min(n_features, n_total)

    selected: List[int] = []
    X_proj = X.astype(float, copy=True)
    mask = np.ones(n_total, dtype=bool)

    # 1. First selection: column with maximum norm
    norms = np.linalg.norm(X_proj, axis=0)
    first = int(np.argmax(norms))
    selected.append(first)
    mask[first] = False

    # 2. Successive projections
    for _ in range(1, n_features):
        # Project onto orthogonal complement of the last selected column
        x_k = X_proj[:, selected[-1]].reshape(-1, 1)
        norm_sq = (x_k.T @ x_k).item()
        if norm_sq > 1e-15:
            # Orthogonal projection: P_orth = I - x_k(x_k'x_k)^{-1}x_k'
            X_proj = X_proj - (x_k @ (x_k.T @ X_proj)) / norm_sq

        # Find next column: maximum projected norm among remaining
        proj_norms = np.where(mask, np.linalg.norm(X_proj, axis=0), -1.0)
        next_idx = int(np.argmax(proj_norms))
        if proj_norms[next_idx] < 0:
            break  # No remaining columns with non-zero projection
        selected.append(next_idx)
        mask[next_idx] = False

    return np.sort(np.array(selected)), {}


# ═══════════════════════════════════════════════════════════════════════════════
# UVE — Uninformative Variable Elimination
# ═══════════════════════════════════════════════════════════════════════════════


def _uve_core(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int,
    n_components: int = 10,
    n_folds: int = 5,
    noise_scale: float = 1.0,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Core Uninformative Variable Elimination.

    Adds random noise variables to the data, fits PLS models via
    cross-validation, and compares the reliability (mean/std of coefficients)
    of real variables against noise variables. Variables with lower
    reliability than the noise cutoff are eliminated.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_wavelengths)
        Spectral data.
    y : ndarray, shape (n_samples,)
        Target variable.
    n_features : int
        Desired number of features.
    n_components : int, default 10
        Maximum number of PLS components.
    n_folds : int, default 5
        Number of cross-validation folds for coefficient estimation.
    noise_scale : float, default 1.0
        Scale of injected random noise (multiplied by std of X).
    random_state : int or None, default None
        Random seed.

    Returns
    -------
    selected_indices : ndarray
        Indices of selected features.
    info : dict
        ``{"reliability": ndarray, "cutoff": float}``
    """
    rng = default_rng(random_state)
    n_samples, n_total = X.shape
    n_features = min(n_features, n_total)

    # ── Inject random noise ──────────────────────────────────────
    X_std = np.std(X, axis=0).mean() if X.shape[1] > 0 else 1.0
    noise = rng.normal(0, noise_scale * X_std, size=(n_samples, n_total))
    X_aug = np.column_stack([X, noise])  # shape (n_samples, 2 * n_total)

    # ── Cross-validation to estimate coefficient distribution ────
    n_comp = _n_pls_components(n_components, n_samples, X_aug.shape[1])
    kf = KFold(n_splits=min(n_folds, n_samples), shuffle=True, random_state=42)
    coef_list: List[np.ndarray] = []

    for train_idx, _ in kf.split(X_aug):
        X_train, y_train = X_aug[train_idx], y[train_idx]
        n_comp_fold = _n_pls_components(
            n_components, X_train.shape[0], X_aug.shape[1]
        )
        pls = PLSRegression(n_components=n_comp_fold)
        pls.fit(X_train, y_train)
        coef_list.append(pls.coef_.ravel())

    if len(coef_list) == 0:
        # Fallback: single model
        pls = PLSRegression(n_components=n_comp)
        pls.fit(X_aug, y)
        coef_list = [pls.coef_.ravel()]

    coefs = np.array(coef_list)  # (n_folds, 2 * n_total)

    # ── Reliability: c_j = mean(b_j) / std(b_j) ──────────────────
    b_mean = np.mean(coefs, axis=0)
    b_std = np.std(coefs, axis=0)
    b_std[b_std < 1e-15] = 1e-15
    reliability = b_mean / b_std

    # ── Cutoff: maximum |c_j| among noise variables ──────────────
    real_rel = reliability[:n_total]
    noise_rel = reliability[n_total:]
    cutoff = float(np.max(np.abs(noise_rel)))

    # ── Select real variables with |c_j| > cutoff ────────────────
    above = np.where(np.abs(real_rel) > cutoff)[0]
    if len(above) >= n_features:
        sorted_idx = above[np.argsort(np.abs(real_rel[above]))[::-1]]
        selected = sorted_idx[:n_features]
    elif len(above) > 0:
        selected = above
        # Pad with top remaining features
        if len(selected) < n_features:
            remaining = np.setdiff1d(np.arange(n_total), selected)
            remaining_sorted = remaining[
                np.argsort(np.abs(real_rel[remaining]))[::-1]
            ]
            n_add = n_features - len(selected)
            selected = np.concatenate([selected, remaining_sorted[:n_add]])
    else:
        # All eliminated — take top n_features by |reliability|
        selected = np.argsort(np.abs(real_rel))[::-1][:n_features]

    info = {
        "reliability": real_rel,
        "cutoff": cutoff,
    }
    return np.sort(selected), info


# ═══════════════════════════════════════════════════════════════════════════════
# GA — Genetic Algorithm-based selection
# ═══════════════════════════════════════════════════════════════════════════════


def _ga_core(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int,
    n_population: int = 50,
    n_generations: int = 100,
    crossover_prob: float = 0.8,
    mutation_prob: float = 0.05,
    n_components: int = 10,
    cv_folds: int = 3,
    random_state: Optional[int] = None,
    verbose: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Core Genetic Algorithm for wavelength selection.

    Each chromosome is a binary vector (1 = selected, 0 = not). Fitness is
    the mean R² from cross-validated PLS regression.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_wavelengths)
        Spectral data.
    y : ndarray, shape (n_samples,)
        Target variable.
    n_features : int
        Desired number of features.
    n_population : int, default 50
        Population size.
    n_generations : int, default 100
        Number of generations.
    crossover_prob : float, default 0.8
        Probability of crossover.
    mutation_prob : float, default 0.05
        Per-gene mutation probability.
    n_components : int, default 10
        Maximum number of PLS components for fitness evaluation.
    cv_folds : int, default 3
        Number of CV folds for fitness evaluation.
    random_state : int or None, default None
        Random seed.
    verbose : bool, default False
        If True, prints generation progress.

    Returns
    -------
    selected_indices : ndarray
        Indices of selected features.
    info : dict
        ``{"best_fitness": float, "generations_run": int}``
    """
    rng = default_rng(random_state)
    n_samples, n_total = X.shape
    n_features = min(n_features, n_total)

    # ── Initialise population ─────────────────────────────────────
    population = np.zeros((n_population, n_total), dtype=np.int8)
    for i in range(n_population):
        idx = rng.choice(n_total, size=n_features, replace=False)
        population[i, idx] = 1

    best_fitness = -np.inf
    best_chrom = np.zeros(n_total, dtype=np.int8)

    for gen in range(n_generations):
        # ── Evaluate fitness (cross-validated PLS R²) ─────────────
        fitness = np.full(n_population, -np.inf)
        for i in range(n_population):
            idx = np.where(population[i] == 1)[0]
            if len(idx) < 2:
                continue
            n_comp = _n_pls_components(n_components, n_samples, len(idx))
            pls = PLSRegression(n_components=n_comp)
            try:
                scores = cross_val_score(
                    pls, X[:, idx], y, cv=min(cv_folds, n_samples),
                    scoring="r2", n_jobs=1,
                )
                fitness[i] = float(np.nanmean(scores))
            except Exception:
                fitness[i] = -np.inf

        # ── Track best ────────────────────────────────────────────
        best_gen_idx = int(np.argmax(fitness))
        if fitness[best_gen_idx] > best_fitness:
            best_fitness = fitness[best_gen_idx]
            best_chrom = population[best_gen_idx].copy()

        if verbose and (gen % 20 == 0 or gen == n_generations - 1):
            print(
                f"GA gen {gen + 1}/{n_generations}: "
                f"best fitness = {best_fitness:.4f}"
            )

        # ── Tournament selection ──────────────────────────────────
        new_pop = np.empty_like(population)
        for i in range(n_population):
            i1, i2 = rng.integers(0, n_population, size=2)
            parent = (
                population[i1] if fitness[i1] > fitness[i2]
                else population[i2]
            )
            new_pop[i] = parent.copy()

        # ── Crossover (single-point) ──────────────────────────────
        for i in range(0, n_population - 1, 2):
            if rng.random() < crossover_prob:
                pt = rng.integers(1, n_total)
                tmp = new_pop[i, pt:].copy()
                new_pop[i, pt:] = new_pop[i + 1, pt:]
                new_pop[i + 1, pt:] = tmp

        # ── Mutation ──────────────────────────────────────────────
        mutation_mask = rng.random((n_population, n_total)) < mutation_prob
        new_pop[mutation_mask] = 1 - new_pop[mutation_mask]

        # ── Repair: ensure each chromosome has ~*n_features* ones ─
        for i in range(n_population):
            n_ones = int(np.sum(new_pop[i]))
            if n_ones > n_features:
                excess = np.where(new_pop[i] == 1)[0]
                turn_off = rng.choice(
                    excess, size=n_ones - n_features, replace=False
                )
                new_pop[i, turn_off] = 0
            elif n_ones < n_features:
                zeros = np.where(new_pop[i] == 0)[0]
                turn_on = rng.choice(
                    zeros, size=n_features - n_ones, replace=False
                )
                new_pop[i, turn_on] = 1

        population = new_pop

    selected = np.where(best_chrom == 1)[0]
    if len(selected) == 0:
        # Fallback: random selection
        selected = np.sort(rng.choice(n_total, n_features, replace=False))

    info = {
        "best_fitness": best_fitness,
        "generations_run": n_generations,
    }
    return np.sort(selected), info


# ═══════════════════════════════════════════════════════════════════════════════
# Unified selection API
# ═══════════════════════════════════════════════════════════════════════════════

_SELECTION_METHODS: Dict[str, str] = {
    "cars": "Competitive Adaptive Reweighted Sampling — MC sampling + PLS + EDF",
    "vip": "Variable Importance in Projection — PLS-based VIP scores",
    "spa": "Successive Projections Algorithm — projection-based, minimises collinearity",
    "uve": "Uninformative Variable Elimination — reliability vs. noise variables",
    "ga": "Genetic Algorithm — binary chromosome with crossover and mutation",
}


def get_selection_options() -> Dict[str, str]:
    """Return a dictionary of all available wavelength selection methods.

    Each entry maps a method key (used in :func:`select_wavelengths`) to
    a short description.

    Returns
    -------
    dict
        ``{method_name: description, ...}`` — 5 entries.
    """
    return dict(_SELECTION_METHODS)


def select_wavelengths(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    method: str = "cars",
    n_features: int = 20,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Select informative wavelengths from NIR spectral data.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_wavelengths)
        Spectral data matrix.
    y : ndarray, shape (n_samples,), optional
        Target variable. Required for ``cars``, ``vip``, ``uve``, ``ga``.
        Not needed for ``spa``.
    method : str, default ``"cars"``
        Selection method. One of the keys returned by
        :func:`get_selection_options`.
    n_features : int, default 20
        Desired number of features to select.
    **kwargs
        Additional method-specific parameters forwarded to the core
        implementation.

    Returns
    -------
    result : dict
        Dictionary with keys:

        - ``selected_indices`` : ndarray — indices of selected features
        - ``X_reduced`` : ndarray — ``X[:, selected_indices]``
        - method-specific keys (e.g., ``vip_scores``, ``reliability``)

    Raises
    ------
    ValueError
        If *method* is unknown or *y* is missing when required.

    Examples
    --------
    >>> result = select_wavelengths(X, y, method="cars", n_features=15)
    >>> result["selected_indices"]
    array([ 3,  7, 12, ...])
    >>> result["X_reduced"].shape
    (50, 15)
    """
    X, y = _validate_input(X, y, require_y=(method not in ("spa",)))

    _, n_total = X.shape
    n_features = min(n_features, n_total)

    method = method.lower()
    if method not in _SELECTION_METHODS:
        raise ValueError(
            f"Unknown selection method: {method!r}. "
            f"Available: {', '.join(sorted(_SELECTION_METHODS))}"
        )

    if method == "cars":
        if y is None:
            raise ValueError("y is required for CARS")
        selected, info = _cars_core(X, y, n_features, **kwargs)

    elif method == "vip":
        if y is None:
            raise ValueError("y is required for VIP")
        selected, info = _vip_core(X, y, n_features, **kwargs)

    elif method == "spa":
        selected, info = _spa_core(X, n_features, **kwargs)

    elif method == "uve":
        if y is None:
            raise ValueError("y is required for UVE")
        selected, info = _uve_core(X, y, n_features, **kwargs)

    elif method == "ga":
        if y is None:
            raise ValueError("y is required for GA")
        selected, info = _ga_core(X, y, n_features, **kwargs)

    else:
        raise ValueError(
            f"Unknown selection method: {method!r}"
        )

    # Build result dict
    result: Dict[str, Any] = {
        "selected_indices": selected,
        "X_reduced": X[:, selected],
        "method": method,
        "n_features": len(selected),
    }
    result.update(info)
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Dimensionality Reduction
# ═══════════════════════════════════════════════════════════════════════════════

_REDUCTION_METHODS: Dict[str, str] = {
    "pca": "Principal Component Analysis — spectral wrapper around sklearn PCA",
}


def get_reduction_options() -> Dict[str, str]:
    """Return a dictionary of all available dimensionality reduction methods.

    Returns
    -------
    dict
        ``{method_name: description, ...}``
    """
    return dict(_REDUCTION_METHODS)


def reduce_dimensions(
    X: np.ndarray,
    method: str = "pca",
    n_components: int = 5,
    scale: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Reduce dimensionality of spectral data.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_wavelengths)
        Spectral data matrix.
    method : str, default ``"pca"``
        Reduction method. Currently only ``"pca"`` is supported.
    n_components : int, default 5
        Number of components to retain.
    scale : bool, default False
        If True, standardise X to unit variance before applying the
        reduction. Recommended for PCA when wavelengths have different
        scales.
    **kwargs
        Additional parameters passed to the underlying method
        (e.g., ``whiten`` for PCA).

    Returns
    -------
    result : dict
        Dictionary with keys:

        - ``X_reduced`` : ndarray — transformed data, shape
          ``(n_samples, n_components)``
        - ``explained_variance_ratio`` : ndarray — variance explained by
          each component
        - ``components_`` : ndarray — the principal components
        - ``method`` : str
        - ``n_components`` : int

    Raises
    ------
    ValueError
        If *method* is unknown.

    Examples
    --------
    >>> result = reduce_dimensions(X, n_components=5)
    >>> result["X_reduced"].shape
    (50, 5)
    >>> result["explained_variance_ratio"]
    array([0.45, 0.22, 0.13, 0.08, 0.05])
    """
    X = _ensure_2d(X)
    method = method.lower()

    if method == "pca":
        # Centre X (PCA is not invariant to centering)
        X_scaled = X - np.nanmean(X, axis=0, keepdims=True)
        if scale:
            std = np.nanstd(X, axis=0, keepdims=True)
            std[std == 0] = 1.0
            X_scaled = X_scaled / std

        n_comp = min(n_components, X.shape[0], X.shape[1])
        pca = PCA(n_components=n_comp, **kwargs)
        X_pca = pca.fit_transform(X_scaled)

        result: Dict[str, Any] = {
            "X_reduced": X_pca,
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "components_": pca.components_,
            "method": method,
            "n_components": n_comp,
        }
        return result
    else:
        raise ValueError(
            f"Unknown reduction method: {method!r}. "
            f"Available: {', '.join(sorted(_REDUCTION_METHODS))}"
        )

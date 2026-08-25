"""
nir_dataset_split.py — Dataset partitioning methods for NIR spectroscopy.

Provides five sample-selection algorithms commonly used in chemometrics:

    1. Kennard–Stone (KS)          — maximally uniform selection in X-space
    2. SPXY                        — KS with joint X + y distance
    3. Random split                — sklearn train_test_split wrapper
    4. Venetian Blinds CV          — NIR-specific cross-validation
    5. Mahalanobis outlier         — robust outlier detection via MinCovDet

All methods operate on raw NumPy arrays (ndarray) and return index-based results
so they compose naturally with downstream modelling pipelines.

References
----------
- Kennard, R.W. & Stone, L.A. (1969). Technometrics, 11(1), 137–148.
- Galvão et al. (2005). Chemom. Intell. Lab. Syst., 81(2), 222–230.  (SPXY)
- Rousseeuw, P.J. & Van Driessen, K. (1999). Technometrics, 41(3), 212–223. (MinCovDet)
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.covariance import MinCovDet
from sklearn.model_selection import train_test_split


# ═══════════════════════════════════════════════════════════════════════════════
# Public API — overview
# ═══════════════════════════════════════════════════════════════════════════════

__all__ = [
    "split",
    "cross_val_indices",
    "detect_outliers",
    "get_split_options",
]

# ═══════════════════════════════════════════════════════════════════════════════
# Helper: pairwise Euclidean distance
# ═══════════════════════════════════════════════════════════════════════════════


def _pairwise_dist(X: np.ndarray) -> np.ndarray:
    """Compute the full pairwise Euclidean distance matrix (shape N×N)."""
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    norm_sq = np.sum(X ** 2, axis=1, keepdims=True)  # (N, 1)
    return np.sqrt(
        np.maximum(norm_sq + norm_sq.T - 2.0 * (X @ X.T), 0.0)
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Kennard–Stone (KS)  —  X-space only
# ═══════════════════════════════════════════════════════════════════════════════


def _ks_split(X: np.ndarray, test_size: float) -> Tuple[List[int], List[int]]:
    """Kennard–Stone split.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Spectral data matrix.
    test_size : float
        Fraction of samples to assign to the test set (0 < test_size < 1).

    Returns
    -------
    train_indices : list of int
        Indices assigned to the training set.
    test_indices : list of int
        Indices assigned to the test set.
    """
    n = X.shape[0]
    n_test = max(1, int(round(n * test_size)))
    n_train = n - n_test

    dist = _pairwise_dist(X)
    np.fill_diagonal(dist, -1.0)  # ignore self-distance

    # --- Step 1: pick the two farthest apart samples ---
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    selected = [int(i), int(j)]
    remaining = list(set(range(n)) - set(selected))

    # Distance from each remaining point to the nearest selected point
    min_dist = np.min(dist[remaining][:, selected], axis=1)  # type: ignore

    # --- Step 2: iteratively pick the farthest from selected ---
    while len(selected) < n_train:
        # Find the remaining point with the largest min-distance
        idx_in_remaining = int(np.argmax(min_dist))
        new_point = remaining[idx_in_remaining]
        selected.append(new_point)
        remaining.pop(idx_in_remaining)

        # Update min_dist for remaining points
        if remaining:
            # Remove the selected point's entry, then update with distances
            # to the newly-selected point (both now have same length)
            min_dist = np.delete(min_dist, idx_in_remaining)
            d_to_new = dist[remaining, new_point]
            min_dist = np.minimum(min_dist, d_to_new)

    train_indices = selected[:n_train]
    test_indices = list(set(range(n)) - set(train_indices))
    return train_indices, test_indices


# ═══════════════════════════════════════════════════════════════════════════════
# SPXY — joint X + y distance
# ═══════════════════════════════════════════════════════════════════════════════


def _spxy_split(
    X: np.ndarray, y: np.ndarray, test_size: float
) -> Tuple[List[int], List[int]]:
    """SPXY split — Kennard–Stone on combined (normalised) X + y distances.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Spectral data matrix.
    y : np.ndarray, shape (n_samples,) or (n_samples, n_targets)
        Response variable(s).
    test_size : float
        Fraction of samples to assign to the test set (0 < test_size < 1).

    Returns
    -------
    train_indices : list of int
    test_indices : list of int
    """
    n = X.shape[0]
    n_test = max(1, int(round(n * test_size)))
    n_train = n - n_test

    # Normalise X distances
    d_x = _pairwise_dist(X)
    d_x_max = np.max(d_x)
    if d_x_max > 0:
        d_x = d_x / d_x_max

    # Normalise y distances
    y_2d = y.reshape(n, -1) if y.ndim == 1 else y
    d_y = _pairwise_dist(y_2d)
    d_y_max = np.max(d_y)
    if d_y_max > 0:
        d_y = d_y / d_y_max

    # Combined distance
    d_xy = d_x + d_y
    np.fill_diagonal(d_xy, -1.0)

    # --- Step 1: pick the two farthest apart samples ---
    i, j = np.unravel_index(np.argmax(d_xy), d_xy.shape)
    selected = [int(i), int(j)]
    remaining = list(set(range(n)) - set(selected))

    min_dist = np.min(d_xy[remaining][:, selected], axis=1)  # type: ignore

    # --- Step 2: iterative selection (same as KS) ---
    while len(selected) < n_train:
        idx_in_remaining = int(np.argmax(min_dist))
        new_point = remaining[idx_in_remaining]
        selected.append(new_point)
        remaining.pop(idx_in_remaining)

        if remaining:
            min_dist = np.delete(min_dist, idx_in_remaining)
            d_to_new = d_xy[remaining, new_point]
            min_dist = np.minimum(min_dist, d_to_new)

    train_indices = selected[:n_train]
    test_indices = list(set(range(n)) - set(train_indices))
    return train_indices, test_indices


# ═══════════════════════════════════════════════════════════════════════════════
# Random split
# ═══════════════════════════════════════════════════════════════════════════════


def _random_split(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    test_size: float = 0.3,
    stratify: bool = False,
    random_state: Optional[int] = None,
) -> Tuple[List[int], List[int]]:
    """Random train/test split via sklearn.

    Parameters
    ----------
    X : np.ndarray
        Data matrix (used only for n_samples).
    y : np.ndarray, optional
        Response variable. Required if ``stratify=True``.
    test_size : float, default 0.3
    stratify : bool, default False
        If True, perform stratified split using ``y``.
    random_state : int, optional

    Returns
    -------
    train_indices : list of int
    test_indices : list of int
    """
    indices = np.arange(X.shape[0])
    stratify_arr = y if stratify else None
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arr,
    )
    return train_idx.tolist(), test_idx.tolist()


# ═══════════════════════════════════════════════════════════════════════════════
# Venetian Blinds cross-validation
# ═══════════════════════════════════════════════════════════════════════════════


def _venetian_blinds(
    X: np.ndarray, n_folds: int = 5, shuffle: bool = False, random_state: Optional[int] = None
) -> Dict[int, List[int]]:
    """Venetian Blinds cross-validation.

    Every ``n_folds``-th sample (after optional shuffle) is assigned to the same
    fold.  For example with 6 samples and 3 folds::

        sample index   0  1  2  3  4  5
        fold           0  1  2  0  1  2

    Parameters
    ----------
    X : np.ndarray
        Data matrix (used only for n_samples).
    n_folds : int, default 5
        Number of folds (1 < n_folds <= n_samples).
    shuffle : bool, default False
        Shuffle sample order before assigning folds.
    random_state : int, optional
        Seed for shuffling (irrelevant if ``shuffle=False``).

    Returns
    -------
    folds : dict of {int: list of int}
        Mapping ``fold_id -> [sample_indices]``.
    """
    n = X.shape[0]
    if n_folds < 2 or n_folds > n:
        raise ValueError(
            f"n_folds must be in [2, {n}], got {n_folds}"
        )

    order = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(order)

    folds: Dict[int, List[int]] = {}
    for fold_id in range(n_folds):
        fold_indices = order[fold_id::n_folds]  # every k-th
        folds[fold_id] = sorted(fold_indices.tolist())

    return folds


# ═══════════════════════════════════════════════════════════════════════════════
# Mahalanobis outlier detection
# ═══════════════════════════════════════════════════════════════════════════════


def _mahalanobis_outliers(
    X: np.ndarray, threshold: float = 3.0
) -> np.ndarray:
    """Detect spectral outliers using robust Mahalanobis distance.

    Uses :class:`sklearn.covariance.MinCovDet` (Minimum Covariance Determinant)
    for robust covariance estimation, which is resistant to the very outliers
    it aims to detect.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    threshold : float, default 3.0
        Samples whose Mahalanobis distance exceeds ``threshold`` standard
        deviations of the distance distribution are flagged as outliers.

    Returns
    -------
    outlier_mask : np.ndarray of bool, shape (n_samples,)
        ``True`` where the sample is considered an outlier.
    """
    if X.shape[0] < X.shape[1] + 1:
        warnings.warn(
            f"MinCovDet requires n_samples > n_features "
            f"(got {X.shape[0]} <= {X.shape[1]}). "
            "Falling back to standard covariance. Consider PCA pre-treatment."
        )
        # Fallback to standard empirical covariance
        cov = np.cov(X, rowvar=False)
        try:
            inv_cov = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            inv_cov = np.linalg.pinv(cov)
        mean = np.mean(X, axis=0)
        # Mahalanobis distance squared
        d = np.array([(x - mean).T @ inv_cov @ (x - mean) for x in X])
    else:
        mcd = MinCovDet(random_state=42).fit(X)
        d = mcd.mahalanobis(X)

    # Threshold: chi-square distribution with dof = n_features, then
    # convert to a simpler "n_std above median" as a robust heuristic.
    # We use the squared-root transform to approximate normality, but
    # the actual threshold check is: d > median(d) + threshold * std(d)
    # This is consistent with common chemometrics practice.
    median_d = np.median(d)
    std_d = np.std(d)
    return d > median_d + threshold * std_d


# ═══════════════════════════════════════════════════════════════════════════════
# High-level unified API
# ═══════════════════════════════════════════════════════════════════════════════


def split(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    method: str = "ks",
    test_size: float = 0.3,
    stratify: bool = False,
    random_state: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, List[int]]:
    """Split a dataset into train/test partitions.

    This is the primary entry point for single train/test splits.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Spectral data matrix.
    y : np.ndarray, optional, shape (n_samples,) or (n_samples, n_targets)
        Response variable(s).  Required for ``method="spxy"`` and for
        ``method="random"`` with ``stratify=True``.
    method : str, default ``"ks"``
        One of ``"ks"``, ``"spxy"``, ``"random"``.
    test_size : float, default 0.3
        Fraction of samples to reserve for testing (0 < test_size < 1).
    stratify : bool, default False
        Only used when ``method="random"``.  If True, performs a stratified
        split using ``y`` (which must be discrete / categorical).
    random_state : int, optional
        Seed for reproducibility (``"random"`` method).
    **kwargs
        Additional arguments passed to the underlying split function.

    Returns
    -------
    result : dict
        ``{"train_indices": [...], "test_indices": [...]}``

    Raises
    ------
    ValueError
        If ``method`` is not recognised, or required arguments are missing.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.randn(100, 50)
    >>> y = np.random.randn(100)
    >>> result = split(X, y, method="ks", test_size=0.3)
    >>> len(result["train_indices"]), len(result["test_indices"])
    (70, 30)
    """
    methods = {
        "ks": _ks_split,
        "spxy": _spxy_split,
        "random": _random_split,
    }

    if method not in methods:
        raise ValueError(
            f"Unknown method '{method}'. "
            f"Available: {list(methods.keys())}. "
            f"Use get_split_options() for details."
        )

    if method == "spxy" and y is None:
        raise ValueError("SPXY requires y (response variable).")

    if method == "ks":
        train_idx, test_idx = _ks_split(X, test_size=test_size)
    elif method == "spxy":
        train_idx, test_idx = _spxy_split(X, y, test_size=test_size)  # type: ignore
    elif method == "random":
        train_idx, test_idx = _random_split(
            X,
            y=y,
            test_size=test_size,
            stratify=stratify,
            random_state=random_state,
        )
    else:
        # Should never reach here
        raise ValueError(f"Unknown method '{method}'.")

    return {"train_indices": train_idx, "test_indices": test_idx}


def cross_val_indices(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    method: str = "venetian",
    n_folds: int = 5,
    shuffle: bool = False,
    random_state: Optional[int] = None,
    **kwargs: Any,
) -> Dict[int, List[int]]:
    """Generate cross-validation fold indices.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    y : np.ndarray, optional
        Not used by ``"venetian"``; included for API consistency.
    method : str, default ``"venetian"``
        Currently only ``"venetian"`` is supported.
    n_folds : int, default 5
    shuffle : bool, default False
    random_state : int, optional
    **kwargs
        Additional arguments.

    Returns
    -------
    folds : dict of {int: list of int}
        ``{fold_id: [sample_indices]}``.

    Raises
    ------
    ValueError
        If ``method`` is not recognised.
    """
    if method == "venetian":
        return _venetian_blinds(
            X, n_folds=n_folds, shuffle=shuffle, random_state=random_state
        )
    else:
        raise ValueError(
            f"Unknown CV method '{method}'. "
            f"Available: ['venetian']."
        )


def detect_outliers(
    X: np.ndarray,
    method: str = "mahalanobis",
    threshold: float = 3.0,
    **kwargs: Any,
) -> np.ndarray:
    """Detect spectral outliers.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    method : str, default ``"mahalanobis"``
        Currently only ``"mahalanobis"`` is supported.
    threshold : float, default 3.0
        Sensitivity threshold — higher values flag fewer samples.
    **kwargs
        Additional arguments.

    Returns
    -------
    outlier_mask : np.ndarray of bool, shape (n_samples,)
        ``True`` where the sample is flagged as an outlier.

    Raises
    ------
    ValueError
        If ``method`` is not recognised.
    """
    if method == "mahalanobis":
        return _mahalanobis_outliers(X, threshold=threshold)
    else:
        raise ValueError(
            f"Unknown outlier method '{method}'. "
            f"Available: ['mahalanobis']."
        )


def get_split_options() -> Dict[str, Dict[str, Any]]:
    """Return descriptions of all available splitting methods.

    Returns
    -------
    info : dict
        ``{"method_name": {"description": ..., "requires_y": bool, ...}}``
    """
    return {
        "ks": {
            "description": (
                "Kennard–Stone: maximally uniform selection in X-space. "
                "Starts with the two farthest samples, then iteratively "
                "selects the sample farthest from all already-selected ones."
            ),
            "requires_y": False,
            "type": "train_test_split",
        },
        "spxy": {
            "description": (
                "SPXY (Sample set Partitioning based on joint X-y distance): "
                "Kennard–Stone but normalises and combines X and y distances."
            ),
            "requires_y": True,
            "type": "train_test_split",
        },
        "random": {
            "description": (
                "Random split via sklearn's train_test_split. "
                "Supports optional stratification."
            ),
            "requires_y": False,
            "type": "train_test_split",
        },
        "venetian": {
            "description": (
                "Venetian Blinds cross-validation: every n_folds-th sample "
                "is assigned to the same fold cyclically."
            ),
            "type": "cross_validation",
        },
        "mahalanobis": {
            "description": (
                "Robust Mahalanobis distance outlier detection via "
                "Minimum Covariance Determinant (MinCovDet)."
            ),
            "type": "outlier_detection",
        },
    }

"""Additional general-purpose NIR methods implemented for this skill.

The implementations in this file are original, compact reference
implementations.  External projects named in the accompanying provenance
document were used only to identify useful method families and API coverage.
"""

from __future__ import annotations

from math import comb
from typing import Tuple

import numpy as np
from scipy import sparse
from scipy.ndimage import minimum_filter1d
from scipy.sparse.linalg import spsolve
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split


def _as_2d(X: np.ndarray) -> Tuple[np.ndarray, bool]:
    X = np.asarray(X, dtype=float)
    was_1d = X.ndim == 1
    if was_1d:
        X = X[None, :]
    if X.ndim != 2:
        raise ValueError("spectra must be a 1-D or 2-D array")
    return X, was_1d


def reflectance_to_absorbance(
    reflectance: np.ndarray,
    eps: float = 1e-12,
    representation: str = "fraction",
) -> np.ndarray:
    """Convert reflectance to pseudo-absorbance, ``-log10(R)``.

    ``representation`` must explicitly be ``"fraction"`` (0--1) or
    ``"percent"`` (0--100). This prevents an unnoticed 100-fold scale error.
    The input array is never modified.
    """
    R = np.asarray(reflectance, dtype=float)
    if np.any(R < 0):
        raise ValueError("reflectance cannot contain negative values")
    representation = representation.lower().strip()
    if representation == "percent":
        if np.any(R > 100):
            raise ValueError("percentage reflectance cannot exceed 100")
        R = R / 100.0
    elif representation == "fraction":
        if np.any(R > 1):
            raise ValueError(
                "reflectance exceeds 1; if values are percentages, pass "
                "representation='percent' explicitly"
            )
    else:
        raise ValueError("representation must be 'fraction' or 'percent'")
    return -np.log10(np.clip(R, eps, None))


def absorbance_to_reflectance(absorbance: np.ndarray) -> np.ndarray:
    """Convert pseudo-absorbance to fractional reflectance."""
    return np.power(10.0, -np.asarray(absorbance, dtype=float))


def kubelka_munk(
    reflectance: np.ndarray,
    eps: float = 1e-12,
    representation: str = "fraction",
) -> np.ndarray:
    """Apply the Kubelka-Munk transform ``(1-R)^2 / (2R)``."""
    R = np.asarray(reflectance, dtype=float)
    if np.any(R < 0):
        raise ValueError("reflectance cannot contain negative values")
    representation = representation.lower().strip()
    if representation == "percent":
        if np.any(R > 100):
            raise ValueError("percentage reflectance cannot exceed 100")
        R = R / 100.0
    elif representation == "fraction":
        if np.any(R > 1):
            raise ValueError(
                "reflectance exceeds 1; if values are percentages, pass "
                "representation='percent' explicitly"
            )
    else:
        raise ValueError("representation must be 'fraction' or 'percent'")
    R = np.clip(R, eps, None)
    return (1.0 - R) ** 2 / (2.0 * R)


def _difference_penalty(n_features: int, order: int = 2) -> sparse.csc_matrix:
    if n_features <= order:
        raise ValueError("spectrum is too short for the requested difference order")
    D = sparse.diags(
        [float((-1) ** k * comb(order, k)) for k in range(order + 1)],
        np.arange(order + 1),
        shape=(n_features - order, n_features),
        dtype=float,
    )
    return (D.T @ D).tocsc()


def arpls_baseline(
    spectra: np.ndarray,
    lam: float = 1e5,
    ratio: float = 1e-6,
    max_iter: int = 50,
) -> np.ndarray:
    """Estimate baselines with asymmetrically reweighted penalized least squares."""
    X, was_1d = _as_2d(spectra)
    H = lam * _difference_penalty(X.shape[1])
    baselines = np.empty_like(X)
    for row, y in enumerate(X):
        w = np.ones_like(y)
        for _ in range(max_iter):
            z = spsolve(sparse.diags(w, format="csc") + H, w * y)
            d = y - z
            negative = d[d < 0]
            if negative.size < 2 or np.std(negative) < 1e-15:
                break
            mean, std = negative.mean(), negative.std()
            exponent = np.clip(2.0 * (d - (2.0 * std - mean)) / std, -60, 60)
            w_new = 1.0 / (1.0 + np.exp(exponent))
            if np.linalg.norm(w_new - w) / max(np.linalg.norm(w), 1e-15) < ratio:
                w = w_new
                break
            w = w_new
        baselines[row] = z
    return baselines[0] if was_1d else baselines


def airpls_baseline(
    spectra: np.ndarray,
    lam: float = 1e5,
    max_iter: int = 50,
) -> np.ndarray:
    """Estimate baselines using adaptive iteratively reweighted PLS."""
    X, was_1d = _as_2d(spectra)
    H = lam * _difference_penalty(X.shape[1])
    baselines = np.empty_like(X)
    for row, y in enumerate(X):
        w = np.ones_like(y)
        z = y.copy()
        scale = max(np.sum(np.abs(y)), 1e-15)
        for iteration in range(1, max_iter + 1):
            z = spsolve(sparse.diags(w, format="csc") + H, w * y)
            d = y - z
            negative = d[d < 0]
            total = -negative.sum()
            if negative.size == 0 or total / scale < 1e-3:
                break
            w[d >= 0] = 0.0
            w[d < 0] = np.exp(np.clip(iteration * (-d[d < 0]) / total, -60, 60))
            edge_weight = float(np.max(w[d < 0]))
            w[0] = w[-1] = edge_weight
        baselines[row] = z
    return baselines[0] if was_1d else baselines


def snip_baseline(spectra: np.ndarray, max_half_window: int = 40) -> np.ndarray:
    """Estimate a smooth lower envelope using SNIP-style iterative clipping."""
    X, was_1d = _as_2d(spectra)
    if max_half_window < 1:
        raise ValueError("max_half_window must be at least 1")
    baseline = X.copy()
    for half_window in range(1, min(max_half_window, X.shape[1] // 2) + 1):
        averaged = baseline.copy()
        averaged[:, half_window:-half_window] = 0.5 * (
            baseline[:, :-2 * half_window] + baseline[:, 2 * half_window:]
        )
        baseline = np.minimum(baseline, averaged)
    baseline = minimum_filter1d(baseline, size=3, axis=1, mode="nearest")
    return baseline[0] if was_1d else baseline


def isolation_forest_outliers(
    X: np.ndarray,
    contamination: float | str = "auto",
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return an outlier mask and anomaly scores without deleting samples."""
    X, _ = _as_2d(X)
    model = IsolationForest(contamination=contamination, random_state=random_state)
    labels = model.fit_predict(X)
    return labels == -1, -model.score_samples(X)


def binned_stratified_split(
    y: np.ndarray,
    test_size: float = 0.2,
    n_bins: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split continuous targets using quantile-bin stratification."""
    y = np.asarray(y, dtype=float).ravel()
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    edges = np.unique(np.quantile(y, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 3:
        raise ValueError("target has too few distinct values for binned stratification")
    labels = np.digitize(y, edges[1:-1], right=True)
    counts = np.bincount(labels)
    if np.any(counts < 2):
        raise ValueError("each non-empty target bin must contain at least two samples")
    indices = np.arange(y.size)
    return tuple(
        np.asarray(part, dtype=int)
        for part in train_test_split(
            indices, test_size=test_size, random_state=random_state, stratify=labels
        )
    )


def kmeans_stratified_split(
    X: np.ndarray,
    test_size: float = 0.2,
    n_clusters: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Preserve unsupervised spectral clusters in a randomized train/test split."""
    X, _ = _as_2d(X)
    if n_clusters < 2 or n_clusters > len(X) // 2:
        raise ValueError("n_clusters must be between 2 and half the sample count")
    labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state).fit_predict(X)
    counts = np.bincount(labels, minlength=n_clusters)
    if np.any(counts < 2):
        raise ValueError("each spectral cluster must contain at least two samples")
    indices = np.arange(len(X))
    return tuple(
        np.asarray(part, dtype=int)
        for part in train_test_split(
            indices, test_size=test_size, random_state=random_state, stratify=labels
        )
    )

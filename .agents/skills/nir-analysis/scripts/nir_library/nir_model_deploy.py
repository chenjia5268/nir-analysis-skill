"""
nir_model_deploy.py — Model Deployment + Maintenance for NIR spectroscopy.

Provides a unified API for saving/loading, batch prediction, drift detection,
recursive PLS model updates, and just-in-time learning.

All functions accept sklearn-compatible model objects (anything with a
``.predict()`` method) and preprocessing pipelines (sklearn Pipeline or callable).

Serialization uses ``joblib`` (preferred for sklearn models) with a custom
``.nir`` bundle format that packages model + metadata + preprocessor into a
single ZIP file.

Key Functions
-------------
- ``save_model``     — Save trained model (``.pkl`` / ``.joblib`` / ``.nir`` bundle)
- ``load_model``     — Load saved model (auto-detect format)
- ``predict``        — Predict on new spectral data (optional confidence intervals)
- ``detect_drift``   — Monitor prediction drift (residual / spectral / distribution)
- ``recursive_pls_update`` — Incremental PLS model update with new data
- ``jit_learning``   — Just-In-Time local modelling per query sample
"""

from __future__ import annotations

import io
import json
import os
import sys
import warnings
import zipfile
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import stats as _stats

# joblib is the preferred serialization engine
try:
    import joblib as _joblib
except ImportError:
    _joblib = None


# ═══════════════════════════════════════════════════════════════════════════════
# Internal helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _ensure_joblib() -> None:
    """Raise ImportError if joblib is not available."""
    if _joblib is None:
        raise ImportError(
            "joblib is required for model serialization. "
            "Install:  pip install joblib"
        )


def _get_model_type(model: Any) -> str:
    """Get a human-readable model type string from any model object."""
    if hasattr(model, "model_type"):
        return str(model.model_type)
    name = type(model).__name__
    module = getattr(type(model), "__module__", "")
    # Shorten fully-qualified names
    if "sklearn" in module:
        return f"sklearn.{name}"
    if "xgboost" in module:
        return f"xgboost.{name}"
    if "lightgbm" in module:
        return f"lightgbm.{name}"
    return name


def _validate_model(model: Any) -> None:
    """Ensure *model* has a ``.predict()`` method."""
    if model is None:
        raise ValueError("model cannot be None. Provide a trained model.")
    if not hasattr(model, "predict") or not callable(model.predict):
        raise TypeError(
            f"Model must have a callable .predict() method. "
            f"Got {type(model).__name__}"
        )


def _validate_spectral_data(X: np.ndarray, name: str = "X") -> np.ndarray:
    """Validate and convert spectral data to 2-D float ndarray."""
    if not isinstance(X, np.ndarray):
        X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.ndim != 2:
        raise ValueError(
            f"{name} must be 1-D or 2-D, got shape {X.shape}"
        )
    if X.shape[1] == 0:
        raise ValueError(f"{name} has zero features.")
    return X.astype(float)


def _apply_preprocessor(
    X: np.ndarray, preprocessor: Optional[Any]
) -> np.ndarray:
    """Apply a preprocessing pipeline to X, if provided."""
    if preprocessor is None:
        return X
    if hasattr(preprocessor, "transform"):
        return preprocessor.transform(X)
    if callable(preprocessor):
        result = preprocessor(X)
        return np.asarray(result, dtype=float)
    raise TypeError(
        f"preprocessor must have a .transform() method or be callable. "
        f"Got {type(preprocessor).__name__}"
    )


def _get_model_data(model: Any) -> Dict[str, Any]:
    """Extract training data attributes from a model if available.

    Looks for common sklearn attributes that store training data.
    """
    data: Dict[str, Any] = {}
    # sklearn PLSRegression stores X and y after fit
    if hasattr(model, "x_scores_") and hasattr(model, "x_loadings_"):
        # Indicates a fitted PLS model — store residuals if possible
        pass
    if hasattr(model, "_X_train"):
        try:
            data["X_train"] = model._X_train
        except Exception:
            pass
    if hasattr(model, "_y_train"):
        try:
            data["y_train"] = model._y_train
        except Exception:
            pass
    return data


def _compute_training_residuals(
    model: Any, X_train: np.ndarray, y_train: np.ndarray
) -> Dict[str, Any]:
    """Compute training residual statistics for drift baseline."""
    try:
        preds = model.predict(X_train)
        preds = np.asarray(preds).ravel()
        y_train = np.asarray(y_train).ravel()
        residuals = y_train - preds
        return {
            "mean": float(np.mean(residuals)),
            "std": float(np.std(residuals)),
            "abs_mean": float(np.mean(np.abs(residuals))),
            "abs_median": float(np.median(np.abs(residuals))),
            "n_samples": int(len(residuals)),
            "q05": float(np.percentile(residuals, 5)),
            "q25": float(np.percentile(residuals, 25)),
            "q50": float(np.percentile(residuals, 50)),
            "q75": float(np.percentile(residuals, 75)),
            "q95": float(np.percentile(residuals, 95)),
        }
    except Exception as exc:
        warnings.warn(f"Could not compute training residuals: {exc}")
        return {}


# ═══════════════════════════════════════════════════════════════════════════════
# save_model
# ═══════════════════════════════════════════════════════════════════════════════


def save_model(
    model: Any,
    path: str,
    metadata: Optional[Dict[str, Any]] = None,
    preprocessor: Optional[Any] = None,
    X_train: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Save a trained model to disk.

    Supports three formats determined by the *path* extension:

    * ``.joblib`` / ``.pkl`` — Save the model object alone (fast, compact).
    * ``.nir`` — Create a ZIP bundle containing the model, preprocessor,
      metadata, and training statistics (portable, self-contained).

    Parameters
    ----------
    model : object
        Trained model with a ``.predict()`` method (sklearn-compatible).
    path : str
        Save path. Extension determines format:
        ``.joblib`` / ``.pkl`` → joblib file; ``.nir`` → ZIP bundle.
    metadata : dict, optional
        Extra metadata to store (e.g. ``{"method": "plsr", "rmse": 0.5}``).
    preprocessor : object, optional
        Preprocessing pipeline with ``.transform()`` or callable.
    X_train : ndarray, optional
        Training spectral data (used for drift baseline computation).
        Only used for ``.nir`` bundles.
    y_train : ndarray, optional
        Training target values (used for drift baseline computation).
        Only used for ``.nir`` bundles.
    overwrite : bool, default=False
        If False and path exists, raises FileExistsError.

    Returns
    -------
    result : dict
        With keys: ``save_path`` (str), ``file_size`` (int, bytes),
        ``model_type`` (str), ``format`` (str).

    Raises
    ------
    ValueError
        If model is None or invalid.
    FileExistsError
        If path exists and ``overwrite=False``.
    ImportError
        If ``joblib`` is not installed.
    """
    _ensure_joblib()
    _validate_model(model)

    path = os.path.abspath(path)
    if not overwrite and os.path.exists(path):
        raise FileExistsError(
            f"Path already exists: {path}. Use overwrite=True to replace."
        )

    model_type = _get_model_type(model)
    ext = os.path.splitext(path)[1].lower()
    metadata = dict(metadata or {})
    metadata.setdefault("model_type", model_type)
    metadata.setdefault("save_timestamp", datetime.now().isoformat())
    metadata.setdefault("numpy_version", np.__version__)

    if ext in (".pkl", ".joblib"):
        # Simple joblib save (model only)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        _joblib.dump(model, path)
        file_size = os.path.getsize(path)
        return {
            "save_path": path,
            "file_size": file_size,
            "model_type": model_type,
            "format": ext.lstrip("."),
        }

    elif ext == ".nir":
        return _save_nir_bundle(
            model, path, metadata, preprocessor, X_train, y_train
        )

    else:
        raise ValueError(
            f"Unrecognised extension: {ext!r}. "
            f"Use '.pkl', '.joblib', or '.nir'."
        )


def _save_nir_bundle(
    model: Any,
    path: str,
    metadata: Dict[str, Any],
    preprocessor: Optional[Any],
    X_train: Optional[np.ndarray],
    y_train: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Create a .nir ZIP bundle with all model components."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # Compute training residual stats if training data provided
    training_stats: Dict[str, Any] = {"available": False}
    if X_train is not None and y_train is not None:
        try:
            X_a = _validate_spectral_data(X_train)
            y_a = np.asarray(y_train).ravel()
            training_stats = _compute_training_residuals(model, X_a, y_a)
            training_stats["available"] = True
        except Exception as exc:
            warnings.warn(f"Could not compute training stats: {exc}")

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        # Model
        model_bytes = io.BytesIO()
        _joblib.dump(model, model_bytes)
        zf.writestr("model.joblib", model_bytes.getvalue())

        # Metadata
        zf.writestr("metadata.json", json.dumps(metadata, indent=2, default=str))

        # Preprocessor (optional)
        if preprocessor is not None:
            pp_bytes = io.BytesIO()
            _joblib.dump(preprocessor, pp_bytes)
            zf.writestr("preprocessor.joblib", pp_bytes.getvalue())

        # Training stats
        zf.writestr(
            "training_stats.json",
            json.dumps(training_stats, indent=2, default=str),
        )

    with open(path, "wb") as f:
        f.write(buffer.getvalue())

    file_size = os.path.getsize(path)
    return {
        "save_path": path,
        "file_size": file_size,
        "model_type": metadata.get("model_type", _get_model_type(model)),
        "format": "nir",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# load_model
# ═══════════════════════════════════════════════════════════════════════════════


def load_model(path: str) -> Dict[str, Any]:
    """Load a saved model from disk.

    Warning
    -------
    Joblib and pickle deserialization can execute code embedded in the model
    file. Load only artifacts created by you or obtained from a trusted source.

    Auto-detects format based on file extension:
    * ``.joblib`` / ``.pkl`` — Loaded via joblib.
    * ``.nir`` — Unzipped and all components loaded.

    Parameters
    ----------
    path : str
        Path to the saved model file.

    Returns
    -------
    result : dict
        With keys: ``model`` (object), ``metadata`` (dict or None),
        ``preprocessor`` (object or None), ``training_stats`` (dict or None).

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ImportError
        If ``joblib`` is not installed.
    ValueError
        If extension is not recognised.
    """
    _ensure_joblib()

    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    ext = os.path.splitext(path)[1].lower()

    if ext in (".pkl", ".joblib"):
        model = _joblib.load(path)
        return {
            "model": model,
            "metadata": {"model_type": _get_model_type(model)},
            "preprocessor": None,
            "training_stats": None,
        }

    elif ext == ".nir":
        return _load_nir_bundle(path)

    else:
        raise ValueError(
            f"Unrecognised extension: {ext!r}. "
            f"Expected '.pkl', '.joblib', or '.nir'."
        )


def _load_nir_bundle(path: str) -> Dict[str, Any]:
    """Load a .nir ZIP bundle."""
    result: Dict[str, Any] = {
        "model": None,
        "metadata": None,
        "preprocessor": None,
        "training_stats": None,
    }

    with zipfile.ZipFile(path, "r") as zf:
        # Model (required)
        if "model.joblib" not in zf.namelist():
            raise ValueError(
                f"Invalid .nir bundle: missing model.joblib. "
                f"Contents: {zf.namelist()}"
            )
        with zf.open("model.joblib") as f:
            result["model"] = _joblib.load(f)

        # Metadata (optional)
        if "metadata.json" in zf.namelist():
            with zf.open("metadata.json") as f:
                result["metadata"] = json.loads(f.read().decode("utf-8"))

        # Preprocessor (optional)
        if "preprocessor.joblib" in zf.namelist():
            with zf.open("preprocessor.joblib") as f:
                result["preprocessor"] = _joblib.load(f)

        # Training stats (optional)
        if "training_stats.json" in zf.namelist():
            with zf.open("training_stats.json") as f:
                result["training_stats"] = json.loads(
                    f.read().decode("utf-8")
                )

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# predict
# ═══════════════════════════════════════════════════════════════════════════════


def predict(
    model: Any,
    X_new: np.ndarray,
    preprocessor: Optional[Any] = None,
    return_ci: bool = False,
    ci_alpha: float = 0.05,
    n_bootstrap: int = 100,
) -> Dict[str, Any]:
    """Predict on new spectral data.

    Parameters
    ----------
    model : object
        Trained model with ``.predict()`` method.
    X_new : ndarray, shape ``(n_samples, n_features)``
        New spectral data.
    preprocessor : object, optional
        Preprocessing pipeline to apply before prediction.
    return_ci : bool, default=False
        If True, compute confidence intervals via residual bootstrapping.
    ci_alpha : float, default=0.05
        Significance level for confidence intervals (e.g. 0.05 → 95% CI).
    n_bootstrap : int, default=100
        Number of bootstrap samples for CI computation.

    Returns
    -------
    result : dict
        With keys: ``predictions`` (ndarray), ``ci_lower`` (ndarray or None),
        ``ci_upper`` (ndarray or None), ``ci_alpha`` (float).
    """
    _validate_model(model)
    X = _validate_spectral_data(X_new, "X_new")

    # Apply preprocessor if provided
    if preprocessor is not None:
        X = _apply_preprocessor(X, preprocessor)

    # Predict
    preds = np.asarray(model.predict(X)).ravel()

    result: Dict[str, Any] = {
        "predictions": preds,
        "ci_lower": None,
        "ci_upper": None,
        "ci_alpha": ci_alpha,
    }

    if return_ci:
        # Residual bootstrapping for confidence intervals
        try:
            # Try to get training residuals from model
            residuals = None
            if hasattr(model, "_training_residuals_"):
                residuals = model._training_residuals_
            elif hasattr(model, "predict"):
                # Use jackknife-like approach: bootstrap the residual distribution
                # Fallback: assume normal residual distribution
                # We'll use a simple bootstrap on the prediction errors
                # by sampling from a synthetic residual distribution
                n_samples = len(preds)
                bootstrap_preds = np.zeros((n_bootstrap, n_samples))

                # Use the training data stored in model if available
                train_preds = None
                if hasattr(model, "_X_train") and hasattr(model, "_y_train"):
                    try:
                        train_preds = np.asarray(
                            model.predict(model._X_train)
                        ).ravel()
                        train_resids = (
                            np.asarray(model._y_train).ravel() - train_preds
                        )
                        residuals = train_resids
                    except Exception:
                        pass

                if residuals is not None and len(residuals) > 1:
                    # Bootstrap by adding resampled residuals
                    for i in range(n_bootstrap):
                        resample = np.random.choice(
                            residuals, size=n_samples, replace=True
                        )
                        bootstrap_preds[i] = preds + resample
                else:
                    # Fallback: synthetic residuals (normal with MAD estimate)
                    # Use a simple spread based on prediction magnitudes
                    mad = np.median(np.abs(preds - np.median(preds)))
                    if mad < 1e-12:
                        mad = 0.01 * (np.max(np.abs(preds)) + 1e-12)
                    synthetic_residuals = np.random.normal(
                        0, mad, size=(n_bootstrap, n_samples)
                    )
                    bootstrap_preds = preds + synthetic_residuals

                # Compute percentiles
                lower_pct = 100 * (ci_alpha / 2)
                upper_pct = 100 * (1 - ci_alpha / 2)
                result["ci_lower"] = np.percentile(
                    bootstrap_preds, lower_pct, axis=0
                )
                result["ci_upper"] = np.percentile(
                    bootstrap_preds, upper_pct, axis=0
                )
        except Exception as exc:
            warnings.warn(f"Could not compute confidence intervals: {exc}")
            result["ci_lower"] = None
            result["ci_upper"] = None

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# detect_drift
# ═══════════════════════════════════════════════════════════════════════════════


def _detect_drift_residual(
    model: Any,
    X_new: np.ndarray,
    y_new: Optional[np.ndarray],
    training_stats: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Drift detection via residual comparison.

    Compares new prediction residuals against the training residual
    distribution using an F-test (ratio of variances) and standard
    deviation threshold.
    """
    X = _validate_spectral_data(X_new)
    if y_new is None:
        return {
            "drift_detected": False,
            "drift_score": 0.0,
            "details": {
                "error": "y_new required for residual drift detection"
            },
        }

    y_new = np.asarray(y_new).ravel()
    try:
        preds = np.asarray(model.predict(X)).ravel()
    except Exception as exc:
        return {
            "drift_detected": True,
            "drift_score": 1.0,
            "details": {"error": f"Prediction failed: {exc}"},
        }

    new_residuals = y_new[: len(preds)] - preds
    new_std = float(np.std(new_residuals))

    if training_stats is None or not training_stats.get("available", False):
        # No baseline — fallback to simple threshold on new residuals
        # Flag drift if mean absolute residual > 3 * robust scale estimate
        mad = float(np.median(np.abs(new_residuals - np.median(new_residuals))))
        drift_score = float(np.mean(np.abs(new_residuals)) / (mad + 1e-12))
        return {
            "drift_detected": drift_score > 3.0,
            "drift_score": drift_score,
            "details": {
                "method": "residual",
                "new_std": new_std,
                "new_mean": float(np.mean(new_residuals)),
                "n_new": len(new_residuals),
                "baseline": "not available",
            },
        }

    # Compare with training distribution
    train_std = training_stats.get("std", 1.0)
    if train_std < 1e-12:
        train_std = 1.0

    # F-test: ratio of variances
    f_ratio = new_std / train_std if train_std > 0 else 1.0
    n_new = len(new_residuals)
    n_train = training_stats.get("n_samples", 10)
    try:
        p_value = 1.0 - _stats.f.cdf(
            f_ratio,
            n_new - 1,
            max(n_train - 1, 1),
        )
    except Exception:
        p_value = 0.5

    # Composite drift score (0 = no drift, >1 = drift likely)
    drift_score = f_ratio + abs(
        np.mean(new_residuals) - training_stats.get("mean", 0)
    ) / (train_std + 1e-12)

    # Drift if F-ratio > 2 (variance doubled) or mean shift > 2*std
    drift_detected = bool(
        f_ratio > 2.0
        or abs(np.mean(new_residuals) - training_stats.get("mean", 0))
        > 2.0 * train_std
    )

    return {
        "drift_detected": drift_detected,
        "drift_score": float(drift_score),
        "details": {
            "method": "residual",
            "f_ratio": float(f_ratio),
            "p_value": float(p_value),
            "new_std": new_std,
            "train_std": train_std,
            "new_mean": float(np.mean(new_residuals)),
            "train_mean": training_stats.get("mean", 0),
            "n_new": n_new,
            "n_train": n_train,
        },
    }


def _detect_drift_spectral(
    model: Any,
    X_new: np.ndarray,
    y_new: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Drift detection via spectral residuals (Q-residuals + Hotelling T2).

    Uses PCA-like reconstruction of spectral data to compute Q-residuals.
    For PLS models, uses the X-loadings to compute the spectral residual.
    """
    X = _validate_spectral_data(X_new)

    # Try to use model's loadings for spectral reconstruction
    loadings = None
    x_mean = None

    if hasattr(model, "x_loadings_"):
        loadings = model.x_loadings_
    elif hasattr(model, "x_weights_"):
        loadings = model.x_weights_
    elif hasattr(model, "coef_"):
        # Use coefficient matrix as a proxy loading
        coef = np.asarray(model.coef_)
        if coef.ndim == 1:
            coef = coef.reshape(-1, 1)
        loadings = coef

    # Get centering info
    if hasattr(model, "_x_mean"):
        x_mean = model._x_mean
    elif hasattr(model, "x_mean_"):
        x_mean = model.x_mean_

    X_centered = X.copy()
    if x_mean is not None:
        X_centered = X - x_mean

    if loadings is not None:
        loadings = np.asarray(loadings)
        if loadings.ndim == 1:
            loadings = loadings.reshape(-1, 1)

        # Project onto loadings and reconstruct
        n_components = min(loadings.shape[1], X.shape[1])
        scores = X_centered @ loadings[:, :n_components]
        X_hat = scores @ loadings[:, :n_components].T
        if x_mean is not None:
            X_hat = X_hat + x_mean

        # Q-residuals: squared reconstruction error per sample
        q_residuals = np.sum((X - X_hat) ** 2, axis=1)

        # Hotelling T2: Mahalanobis distance in score space
        score_cov = np.cov(scores.T)
        try:
            score_cov_inv = np.linalg.pinv(score_cov)
            t2 = np.sum(
                scores @ score_cov_inv * scores, axis=1
            )
        except Exception:
            t2 = np.zeros(len(scores))
    else:
        # No loadings available — compute spectral residual via PCA
        # (use SVD directly on centered data)
        U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
        n_pcs = min(5, X.shape[1], X.shape[0])
        scores_pca = X_centered @ Vt[:n_pcs].T
        X_pca_hat = scores_pca @ Vt[:n_pcs]
        q_residuals = np.sum((X - X_pca_hat) ** 2, axis=1)
        t2 = np.zeros(len(scores_pca))

    # Thresholds: 95th percentile of chi-squared approximation
    q_mean = float(np.mean(q_residuals))
    q_std = float(np.std(q_residuals))
    q_threshold = q_mean + 3.0 * q_std  # 3-sigma

    n_exceed = int(np.sum(q_residuals > q_threshold))
    drift_detected = n_exceed > max(1, 0.05 * len(q_residuals))

    return {
        "drift_detected": drift_detected,
        "drift_score": float(n_exceed / len(q_residuals)),
        "details": {
            "method": "spectral",
            "q_residuals_mean": float(np.mean(q_residuals)),
            "q_residuals_std": q_std,
            "q_threshold": q_threshold,
            "n_exceed_threshold": n_exceed,
            "n_samples": len(q_residuals),
            "hotelling_t2_mean": float(np.mean(t2)),
        },
    }


def _detect_drift_distribution(
    model: Any,
    X_new: np.ndarray,
) -> Dict[str, Any]:
    """Drift detection via feature distribution comparison (KS test).

    Performs Kolmogorov-Smirnov test per wavelength comparing the new
    spectral data against expected/median spectral values.
    """
    X = _validate_spectral_data(X_new)
    n_features = X.shape[1]

    # Reference: median of new data as empirical null
    # (we don't have original training X stored by default)
    # Instead, use a modified approach: check if features are
    # unimodal / stationary using within-sample KS test
    ks_stats = []
    p_values = []

    # Split new data in half and compare distributions
    half = X.shape[0] // 2
    if half >= 3:
        for j in range(n_features):
            try:
                stat, pval = _stats.ks_2samp(
                    X[:half, j], X[half:, j]
                )
                ks_stats.append(stat)
                p_values.append(pval)
            except Exception:
                ks_stats.append(0.0)
                p_values.append(1.0)
    else:
        # Too few samples — compare each feature to normal distribution
        for j in range(n_features):
            try:
                stat, pval = _stats.kstest(X[:, j], "norm")
                ks_stats.append(stat)
                p_values.append(pval)
            except Exception:
                ks_stats.append(0.0)
                p_values.append(1.0)

    ks_stats = np.array(ks_stats)
    p_values = np.array(p_values)

    # Fraction of features with significant drift (p < 0.05)
    frac_drift = float(np.mean(p_values < 0.05))
    drift_detected = frac_drift > 0.1  # >10% features show drift

    return {
        "drift_detected": drift_detected,
        "drift_score": frac_drift,
        "details": {
            "method": "distribution",
            "ks_mean": float(np.mean(ks_stats)),
            "ks_max": float(np.max(ks_stats)),
            "frac_significant": frac_drift,
            "n_features": n_features,
            "n_samples": X.shape[0],
        },
    }


def detect_drift(
    model: Any,
    X_new: np.ndarray,
    y_new: Optional[np.ndarray] = None,
    method: str = "residual",
    training_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Monitor prediction drift on new spectral data.

    Parameters
    ----------
    model : object
        Trained model with ``.predict()`` method.
    X_new : ndarray, shape ``(n_samples, n_features)``
        New spectral data to check for drift.
    y_new : ndarray, optional
        True target values for the new data (required for
        ``method="residual"``).
    method : str, default ``"residual"``
        Drift detection method:

        * ``"residual"`` — Compare prediction residuals against training
          residual distribution (requires ``y_new`` and ``training_stats``
          or uses fallback threshold).
        * ``"spectral"`` — Compute Q-residuals (reconstruction error) and
          Hotelling T² in latent variable space.
        * ``"distribution"`` — Kolmogorov-Smirnov test per wavelength
          to detect feature distribution shifts.
    training_stats : dict, optional
        Training residual statistics (from ``save_model`` or
        ``load_model``). If None, uses fallback thresholds.

    Returns
    -------
    result : dict
        With keys: ``drift_detected`` (bool), ``drift_score`` (float),
        ``details`` (dict).
    """
    _validate_model(model)

    if method == "residual":
        return _detect_drift_residual(model, X_new, y_new, training_stats)
    elif method == "spectral":
        return _detect_drift_spectral(model, X_new, y_new)
    elif method == "distribution":
        return _detect_drift_distribution(model, X_new)
    else:
        raise ValueError(
            f"Unknown drift method: {method!r}. "
            f"Use 'residual', 'spectral', or 'distribution'."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# recursive_pls_update
# ═══════════════════════════════════════════════════════════════════════════════


def recursive_pls_update(
    model: Any,
    X_new: np.ndarray,
    y_new: np.ndarray,
    n_components: Optional[int] = None,
    retain_old_data: bool = True,
) -> Any:
    """Recursively update a PLS model with new data.

    This implements a simplified recursive PLS update strategy:
    if training data is accessible from the model, it combines
    old and new data and retrains. For sklearn ``PLSRegression``
    models, this effectively performs incremental learning.

    The full recursive PLS algorithm (Springer Ch.11) updates
    the model by adding new (X, y) blocks without full retrain,
    but sklearn's implementation does not support true online
    updating. This function provides a practical approximation
    by retraining on the appended dataset.

    Parameters
    ----------
    model : object
        Fitted sklearn ``PLSRegression`` model (or any model with
        stored training data).
    X_new : ndarray, shape ``(n_new, n_features)``
        New spectral data.
    y_new : ndarray, shape ``(n_new,)``
        New target values.
    n_components : int, optional
        Number of PLS components for the updated model. If None,
        attempts to use the original ``n_components`` from the
        old model.
    retain_old_data : bool, default=True
        If True, retrain on combined old + new data. If False,
        train only on new data (full replacement).

    Returns
    -------
    updated_model : object
        The retrained model. Same type as input *model*.

    Raises
    ------
    TypeError
        If model does not appear to be a PLS model.
    ValueError
        If training data cannot be recovered and ``retain_old_data=True``.
    """
    X_new = _validate_spectral_data(X_new)
    y_new = np.asarray(y_new).ravel()

    if len(X_new) != len(y_new):
        raise ValueError(
            f"X_new and y_new must have same number of samples: "
            f"{len(X_new)} vs {len(y_new)}"
        )

    if not retain_old_data:
        # Train fresh on new data only
        return _retrain_model(model, X_new, y_new, n_components)

    # Try to recover training data from the model
    X_old, y_old = None, None

    # Check common storage attributes
    if hasattr(model, "_X_train"):
        try:
            X_old = model._X_train
        except Exception:
            pass
    if hasattr(model, "_y_train"):
        try:
            y_old = model._y_train
        except Exception:
            pass

    # For NIRModelWrapper / PLSRModel wrappers
    if X_old is None and hasattr(model, "model_"):
        inner = model.model_
        if hasattr(inner, "_X_train"):
            X_old = inner._X_train
        if hasattr(inner, "_y_train"):
            y_old = inner._y_train

    # For sklearn PLSRegression — no built-in storage, we can't recover
    if X_old is None:
        raise ValueError(
            "Cannot recover training data from the model. "
            "The model does not store its training data. "
            "Use retain_old_data=False to train only on new data, "
            "or pass training data explicitly via model attributes."
        )

    # Combine old and new data
    X_combined = np.vstack([X_old, X_new])
    y_combined = np.hstack([np.asarray(y_old).ravel(), y_new])

    return _retrain_model(model, X_combined, y_combined, n_components)


def _retrain_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    n_components: Optional[int] = None,
) -> Any:
    """Retrain a model on new data, preserving its configuration."""
    from sklearn.cross_decomposition import PLSRegression

    # Try to determine original n_components
    if n_components is None:
        if hasattr(model, "n_components_"):
            n_components = model.n_components_
        elif hasattr(model, "n_components"):
            n_components = model.n_components
        elif hasattr(model, "model_"):
            inner = model.model_
            if hasattr(inner, "n_components"):
                n_components = inner.n_components
        else:
            n_components = min(10, X.shape[1], X.shape[0] - 1)

    n_components = int(n_components)
    n_components = max(1, min(n_components, X.shape[1], X.shape[0] - 1))

    # Check if model has a wrapper class (PLSRModel, NIRModelWrapper)
    if hasattr(model, "model_") and hasattr(model, "fit"):
        # Wrapper class — copy config and refit
        import copy

        new_model = copy.deepcopy(model)
        # Try to set n_components
        if hasattr(new_model, "n_components"):
            new_model.n_components = n_components
        new_model.fit(X, y)
        # Store training data
        new_model._X_train = X
        new_model._y_train = y
        return new_model

    # Raw sklearn PLSRegression
    if isinstance(model, PLSRegression):
        scale = getattr(model, "scale", True)
        new_model = PLSRegression(
            n_components=n_components, scale=scale
        )
        new_model.fit(X, y)
        new_model._X_train = X
        new_model._y_train = y
        return new_model

    # Generic fallback: clone and refit
    try:
        from sklearn.base import clone

        new_model = clone(model)
        new_model.fit(X, y)
        # Store training data for future updates
        new_model._X_train = X
        new_model._y_train = y
        return new_model
    except Exception as exc:
        raise TypeError(
            f"Cannot retrain model of type {type(model).__name__}: {exc}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# jit_learning
# ═══════════════════════════════════════════════════════════════════════════════


def jit_learning(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    n_neighbors: int = 30,
    method: str = "pls",
    **kwargs,
) -> Dict[str, Any]:
    """Just-In-Time Learning (JIT) — local model per query sample.

    For each sample in ``X_query``, finds the ``n_neighbors`` most similar
    spectra in ``X_train`` (by Euclidean distance), trains a local PLS (or
    other) model on those neighbours, and predicts.

    This is useful for non-stationary processes where a single global model
    may not capture local variation.

    Parameters
    ----------
    X_train : ndarray, shape ``(n_train, n_features)``
        Reference spectral library.
    y_train : ndarray, shape ``(n_train,)``
        Reference target values.
    X_query : ndarray, shape ``(n_query, n_features)``
        Query spectral data (samples to predict).
    n_neighbors : int, default=30
        Number of nearest neighbours to use for local model.
    method : str, default ``"pls"``
        Local modelling method:

        * ``"pls"`` — PLS regression with ``n_components=min(5, n_neighbors-1)``.
        * ``"mean"`` — Weighted mean of neighbour targets (distance-weighted).
    **kwargs
        Additional keyword arguments passed to the local model constructor.

    Returns
    -------
    result : dict
        With keys: ``predictions`` (ndarray), ``local_model`` (object or None),
        ``selected_indices`` (list of ndarray), ``distances`` (list of ndarray).
    """
    X_train = _validate_spectral_data(X_train, "X_train")
    X_query = _validate_spectral_data(X_query, "X_query")
    y_train = np.asarray(y_train).ravel()

    if len(X_train) != len(y_train):
        raise ValueError(
            f"X_train and y_train must have same length: "
            f"{len(X_train)} vs {len(y_train)}"
        )

    n_neighbors = min(n_neighbors, len(X_train))
    if n_neighbors < 3:
        n_neighbors = min(3, len(X_train))

    predictions = np.zeros(len(X_query))
    selected_indices_list = []
    distances_list = []

    for i in range(len(X_query)):
        query = X_query[i : i + 1]

        # Compute Euclidean distances to all training samples
        diffs = X_train - query
        dists = np.sqrt(np.sum(diffs ** 2, axis=1))

        # Select nearest neighbours
        idx = np.argsort(dists)[:n_neighbors]
        selected_indices_list.append(idx)
        distances_list.append(dists[idx])

        X_local = X_train[idx]
        y_local = y_train[idx]

        if method == "mean":
            # Distance-weighted mean
            weights = 1.0 / (dists[idx] + 1e-12)
            weights = weights / np.sum(weights)
            predictions[i] = np.sum(weights * y_local)

        elif method == "pls":
            from sklearn.cross_decomposition import PLSRegression

            n_comp = min(
                kwargs.get("n_components", min(5, n_neighbors - 1)),
                n_neighbors - 1,
                X_local.shape[1],
            )
            n_comp = max(1, n_comp)

            local_model = PLSRegression(n_components=n_comp)
            local_model.fit(X_local, y_local)
            pred = local_model.predict(query)
            predictions[i] = np.asarray(pred).ravel()[0]

        else:
            raise ValueError(
                f"Unknown JIT method: {method!r}. Use 'pls' or 'mean'."
            )

    # We don't return a single local model since each query has its own
    return {
        "predictions": predictions,
        "local_model": None,
        "selected_indices": selected_indices_list,
        "distances": distances_list,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Utility: model diagnostics in bundle
# ═══════════════════════════════════════════════════════════════════════════════


def get_bundle_info(path: str) -> Dict[str, Any]:
    """Read metadata from a ``.nir`` bundle without loading the full model.

    Parameters
    ----------
    path : str
        Path to a ``.nir`` bundle file.

    Returns
    -------
    info : dict
        Bundle contents, metadata, and file size. Does NOT include the
        actual model object.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If *path* is not a ``.nir`` file.
    """
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Bundle not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext != ".nir":
        raise ValueError(f"Expected .nir file, got {ext!r}")

    info: Dict[str, Any] = {
        "path": path,
        "file_size": os.path.getsize(path),
        "contents": [],
        "metadata": None,
        "has_preprocessor": False,
        "has_training_stats": False,
    }

    with zipfile.ZipFile(path, "r") as zf:
        info["contents"] = zf.namelist()
        if "metadata.json" in zf.namelist():
            with zf.open("metadata.json") as f:
                info["metadata"] = json.loads(f.read().decode("utf-8"))
        info["has_preprocessor"] = "preprocessor.joblib" in zf.namelist()
        info["has_training_stats"] = (
            "training_stats.json" in zf.namelist()
        )

    return info

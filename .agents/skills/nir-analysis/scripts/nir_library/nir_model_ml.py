"""
nir_model_ml.py — Machine learning modeling and ensemble methods for NIR spectroscopy.

Provides 6+ model wrappers (SVM, Random Forest, XGBoost, LightGBM, k-NN, Ensemble)
with a consistent unified API supporting both regression and classification tasks.

Each model wrapper stores the underlying sklearn model as ``.model_`` and exposes
a ``.predict(X)`` method.

Optional dependencies (XGBoost, LightGBM) raise informative ImportError if not
installed — they are never required.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# ── Import nir_core (canonical data contract) ────────────────────────────
try:  # Package import
    from .nir_core import Spectrum, SpectrumCollection
except ImportError:  # Direct module import for standalone use
    from nir_core import Spectrum, SpectrumCollection

# ═══════════════════════════════════════════════════════════════════════════════
# Base wrapper class
# ═══════════════════════════════════════════════════════════════════════════════


class NIRModelWrapper:
    """Lightweight wrapper around a trained sklearn model.

    Provides a consistent interface across all model types:

    * ``.model_`` — the underlying trained estimator (sklearn / xgboost / lightgbm)
    * ``.predict(X)`` — predict on new data, returning ``ndarray``

    Parameters
    ----------
    model : estimator
        A trained estimator object with a ``.predict()`` method.
    model_type : str
        Human-readable model type (e.g., ``"SVM"``, ``"Random Forest"``).
    task : str
        ``"regression"`` or ``"classification"``.
    metadata : dict, optional
        Extra info (training parameters, feature count, etc.).
    """

    def __init__(
        self,
        model: Any,
        model_type: str,
        task: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.model_ = model
        self.model_type = model_type
        self.task = task
        self.metadata = metadata or {}

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict on new spectral data.

        Parameters
        ----------
        X : ndarray, shape ``(n_samples, n_features)``
            Input spectral data.

        Returns
        -------
        ndarray, shape ``(n_samples,)``
            Predicted values (regression) or class labels (classification).
        """
        return self.model_.predict(X)

    def __repr__(self) -> str:
        return (
            f"NIRModelWrapper(model_type={self.model_type!r}, "
            f"task={self.task!r}, model_={type(self.model_).__name__})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Internal: resolve task → estimator class
# ═══════════════════════════════════════════════════════════════════════════════


def _resolve_estimator(module, regressor_name: str, classifier_name: str, task: str):
    """Return the appropriate estimator class for *task*."""
    if task == "regression":
        return getattr(module, regressor_name)
    elif task == "classification":
        return getattr(module, classifier_name)
    else:
        raise ValueError(
            f"task must be 'regression' or 'classification', got {task!r}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# SVM
# ═══════════════════════════════════════════════════════════════════════════════


def build_svm(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    **kwargs,
) -> NIRModelWrapper:
    """Build and train an SVM model.

    Uses :class:`sklearn.svm.SVR` (regression) or :class:`sklearn.svm.SVC`
    (classification).

    Parameters
    ----------
    X : ndarray, shape ``(n_samples, n_features)``
        Training spectral data.
    y : ndarray, shape ``(n_samples,)``
        Target values.
    task : str, default ``"regression"``
        ``"regression"`` or ``"classification"``.
    **kwargs
        Additional keyword arguments passed to the estimator constructor
        (e.g., ``kernel='rbf'``, ``C=1.0``, ``gamma='scale'``).

    Returns
    -------
    NIRModelWrapper
        Trained model with ``.model_`` and ``.predict()``.
    """
    from sklearn import svm as _svm

    estimator_cls = _resolve_estimator(_svm, "SVR", "SVC", task)
    model = estimator_cls(**kwargs)
    model.fit(X, y)
    return NIRModelWrapper(
        model=model,
        model_type="SVM",
        task=task,
        metadata={"kernel": model.get_params().get("kernel", "rbf")},
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Random Forest
# ═══════════════════════════════════════════════════════════════════════════════


def build_random_forest(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    n_estimators: int = 100,
    **kwargs,
) -> NIRModelWrapper:
    """Build and train a Random Forest model.

    Uses :class:`sklearn.ensemble.RandomForestRegressor` (regression) or
    :class:`sklearn.ensemble.RandomForestClassifier` (classification).

    Parameters
    ----------
    X : ndarray, shape ``(n_samples, n_features)``
        Training spectral data.
    y : ndarray, shape ``(n_samples,)``
        Target values.
    task : str, default ``"regression"``
        ``"regression"`` or ``"classification"``.
    n_estimators : int, default 100
        Number of trees in the forest.
    **kwargs
        Additional keyword arguments passed to the estimator constructor
        (e.g., ``max_depth=10``, ``min_samples_leaf=5``).

    Returns
    -------
    NIRModelWrapper
        Trained model with ``.model_`` and ``.predict()``.
    """
    from sklearn import ensemble as _ensemble

    estimator_cls = _resolve_estimator(
        _ensemble, "RandomForestRegressor", "RandomForestClassifier", task
    )
    model = estimator_cls(n_estimators=n_estimators, **kwargs)
    model.fit(X, y)
    return NIRModelWrapper(
        model=model,
        model_type="Random Forest",
        task=task,
        metadata={"n_estimators": n_estimators},
    )


# ═══════════════════════════════════════════════════════════════════════════════
# k-NN
# ═══════════════════════════════════════════════════════════════════════════════


def build_knn(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    n_neighbors: int = 5,
    **kwargs,
) -> NIRModelWrapper:
    """Build and train a k-Nearest Neighbors model.

    Uses :class:`sklearn.neighbors.KNeighborsRegressor` (regression) or
    :class:`sklearn.neighbors.KNeighborsClassifier` (classification).

    Parameters
    ----------
    X : ndarray, shape ``(n_samples, n_features)``
        Training spectral data.
    y : ndarray, shape ``(n_samples,)``
        Target values.
    task : str, default ``"regression"``
        ``"regression"`` or ``"classification"``.
    n_neighbors : int, default 5
        Number of neighbors.
    **kwargs
        Additional keyword arguments passed to the estimator constructor
        (e.g., ``weights='distance'``, ``metric='euclidean'``).

    Returns
    -------
    NIRModelWrapper
        Trained model with ``.model_`` and ``.predict()``.
    """
    from sklearn import neighbors as _neighbors

    estimator_cls = _resolve_estimator(
        _neighbors, "KNeighborsRegressor", "KNeighborsClassifier", task
    )
    model = estimator_cls(n_neighbors=n_neighbors, **kwargs)
    model.fit(X, y)
    return NIRModelWrapper(
        model=model,
        model_type="k-NN",
        task=task,
        metadata={"n_neighbors": n_neighbors},
    )


# ═══════════════════════════════════════════════════════════════════════════════
# XGBoost (optional)
# ═══════════════════════════════════════════════════════════════════════════════


def build_xgboost(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    **kwargs,
) -> NIRModelWrapper:
    """Build and train an XGBoost model.

    Uses :class:`xgboost.XGBRegressor` (regression) or
    :class:`xgboost.XGBClassifier` (classification).

    .. note::
       This is an **optional** dependency.  Install via ``pip install xgboost``.

    Parameters
    ----------
    X : ndarray, shape ``(n_samples, n_features)``
        Training spectral data.
    y : ndarray, shape ``(n_samples,)``
        Target values.
    task : str, default ``"regression"``
        ``"regression"`` or ``"classification"``.
    **kwargs
        Additional keyword arguments passed to the estimator constructor
        (e.g., ``n_estimators=100``, ``max_depth=6``, ``learning_rate=0.1``).

    Returns
    -------
    NIRModelWrapper
        Trained model with ``.model_`` and ``.predict()``.

    Raises
    ------
    ImportError
        If ``xgboost`` is not installed.
    """
    try:
        import xgboost as _xgb
    except ImportError:
        raise ImportError(
            "XGBoost is required for build_xgboost(). "
            "Install:  pip install xgboost"
        )

    estimator_cls = _resolve_estimator(_xgb, "XGBRegressor", "XGBClassifier", task)
    model = estimator_cls(**kwargs)
    model.fit(X, y)
    return NIRModelWrapper(
        model=model,
        model_type="XGBoost",
        task=task,
        metadata=kwargs,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# LightGBM (optional)
# ═══════════════════════════════════════════════════════════════════════════════


def build_lightgbm(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    **kwargs,
) -> NIRModelWrapper:
    """Build and train a LightGBM model.

    Uses :class:`lightgbm.LGBMRegressor` (regression) or
    :class:`lightgbm.LGBMClassifier` (classification).

    .. note::
       This is an **optional** dependency.  Install via ``pip install lightgbm``.

    Parameters
    ----------
    X : ndarray, shape ``(n_samples, n_features)``
        Training spectral data.
    y : ndarray, shape ``(n_samples,)``
        Target values.
    task : str, default ``"regression"``
        ``"regression"`` or ``"classification"``.
    **kwargs
        Additional keyword arguments passed to the estimator constructor
        (e.g., ``n_estimators=100``, ``num_leaves=31``, ``learning_rate=0.1``).

    Returns
    -------
    NIRModelWrapper
        Trained model with ``.model_`` and ``.predict()``.

    Raises
    ------
    ImportError
        If ``lightgbm`` is not installed.
    """
    try:
        import lightgbm as _lgb
    except ImportError:
        raise ImportError(
            "LightGBM is required for build_lightgbm(). "
            "Install:  pip install lightgbm"
        )

    estimator_cls = _resolve_estimator(_lgb, "LGBMRegressor", "LGBMClassifier", task)
    model = estimator_cls(**kwargs)
    model.fit(X, y)
    return NIRModelWrapper(
        model=model,
        model_type="LightGBM",
        task=task,
        metadata=kwargs,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Ensemble
# ═══════════════════════════════════════════════════════════════════════════════


class _EnsemblePredictor:
    """Internal ensemble predictor that averages predictions across models.

    Parameters
    ----------
    models : list of NIRModelWrapper
        Trained model wrappers.
    method : str, default ``"average"``
        ``"average"`` for simple averaging (regression) or
        ``"soft_voting"`` for probability-based voting (classification).
    """

    def __init__(
        self,
        models: List[NIRModelWrapper],
        method: str = "average",
    ):
        if not models:
            raise ValueError("Ensemble requires at least one model.")
        self.models_ = models
        self.method = method
        self.task = models[0].task
        self.model_type = "Ensemble"

        # Detect task automatically if possible
        tasks = {m.task for m in models}
        if len(tasks) > 1:
            raise ValueError(
                f"All models in an ensemble must have the same task. "
                f"Got {tasks}"
            )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict by averaging across all ensemble models.

        Parameters
        ----------
        X : ndarray, shape ``(n_samples, n_features)``
            Input spectral data.

        Returns
        -------
        ndarray, shape ``(n_samples,)``
            Ensemble predictions.
        """
        if self.method == "average":
            # Simple averaging — works for regression and classification labels
            predictions = np.column_stack([m.predict(X) for m in self.models_])
            if self.task == "classification":
                # Majority vote
                from scipy import stats as _stats

                return _stats.mode(predictions, axis=1)[0].ravel()
            else:
                # Mean for regression
                return np.mean(predictions, axis=1)

        elif self.method == "soft_voting":
            if self.task != "classification":
                raise ValueError(
                    "soft_voting is only supported for classification tasks. "
                    "Use 'average' for regression."
                )
            # Collect probability predictions
            probas = []
            for m in self.models_:
                if hasattr(m.model_, "predict_proba"):
                    proba = m.model_.predict_proba(X)
                elif hasattr(m.model_, "decision_function"):
                    # Convert decision function to pseudo-probabilities
                    from scipy.special import expit as _expit

                    dec = m.model_.decision_function(X)
                    if dec.ndim == 1:
                        dec = np.column_stack([-dec, dec])
                    proba = _expit(dec)
                    # Normalise rows to sum to 1
                    proba = proba / proba.sum(axis=1, keepdims=True)
                else:
                    raise ValueError(
                        f"Model {m.model_type} does not support probability "
                        f"predictions required for soft voting."
                    )
                probas.append(proba)

            # Average probabilities across all models
            avg_proba = np.mean(np.stack(probas, axis=0), axis=0)
            return np.argmax(avg_proba, axis=1)

        else:
            raise ValueError(
                f"Unknown ensemble method: {self.method!r}. "
                f"Use 'average' or 'soft_voting'."
            )


def build_ensemble(
    models: List[NIRModelWrapper],
    X: np.ndarray,
    y: np.ndarray,
    method: str = "average",
) -> _EnsemblePredictor:
    """Build an ensemble predictor from a list of trained models.

    The ensemble does **not** retrain — it combines pre-trained model
    predictions by averaging (regression) or voting (classification).

    Parameters
    ----------
    models : list of NIRModelWrapper
        Trained model wrappers to include in the ensemble.
    X : ndarray, shape ``(n_samples, n_features)``
        Training data (not used for ensemble, but required for API consistency).
    y : ndarray, shape ``(n_samples,)``
        Target values (not used for ensemble, but required for API consistency).
    method : str, default ``"average"``
        Combination method:

        * ``"average"`` — average predictions (regression: mean;
          classification: majority vote).
        * ``"soft_voting"`` — probability-weighted voting (classification only).

    Returns
    -------
    _EnsemblePredictor
        Ensemble predictor with ``.predict(X)`` method.

    Examples
    --------
    >>> rf = build_random_forest(X, y, task='regression')
    >>> svm = build_svm(X, y, task='regression')
    >>> ensemble = build_ensemble([rf, svm], X, y, method='average')
    >>> preds = ensemble.predict(X_new)
    """
    return _EnsemblePredictor(models, method=method)


# ═══════════════════════════════════════════════════════════════════════════════
# Model options listing
# ═══════════════════════════════════════════════════════════════════════════════

_MODEL_OPTIONS: Dict[str, Dict[str, Any]] = {
    "svm": {
        "description": "Support Vector Machine — SVR (regression) / SVC (classification). "
        "Effective for high-dimensional spectral data. Supports linear, RBF, and polynomial kernels.",
        "build_func": "build_svm",
        "key_params": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
        "optional": False,
    },
    "random_forest": {
        "description": "Random Forest — ensemble of decision trees. Robust to noise, "
        "handles non-linear relationships, provides feature importance.",
        "build_func": "build_random_forest",
        "key_params": {"n_estimators": 100, "max_depth": None},
        "optional": False,
    },
    "knn": {
        "description": "k-Nearest Neighbors — distance-based method. Simple and "
        "interpretable, useful for spectral library matching.",
        "build_func": "build_knn",
        "key_params": {"n_neighbors": 5, "metric": "euclidean"},
        "optional": False,
    },
    "xgboost": {
        "description": "XGBoost — gradient boosted trees. State-of-the-art for "
        "structured/tabular data. Optional: pip install xgboost",
        "build_func": "build_xgboost",
        "key_params": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 6},
        "optional": True,
    },
    "lightgbm": {
        "description": "LightGBM — efficient gradient boosting with leaf-wise tree "
        "growth. Faster than XGBoost for large datasets. Optional: pip install lightgbm",
        "build_func": "build_lightgbm",
        "key_params": {"n_estimators": 100, "num_leaves": 31, "learning_rate": 0.1},
        "optional": True,
    },
    "ensemble": {
        "description": "Ensemble — combine multiple models via averaging (regression) "
        "or soft voting (classification). Typically improves robustness.",
        "build_func": "build_ensemble",
        "key_params": {"method": "average"},
        "optional": False,
    },
}


def get_model_options() -> Dict[str, Dict[str, Any]]:
    """Return descriptions of all available model types.

    Returns
    -------
    dict
        ``{model_key: {"description": str, "build_func": str, "key_params": dict, "optional": bool}}``
        — at least 6 entries.
    """
    return dict(_MODEL_OPTIONS)


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience: build any model by name
# ═══════════════════════════════════════════════════════════════════════════════

_BUILD_FUNCS: Dict[str, Any] = {
    "svm": build_svm,
    "random_forest": build_random_forest,
    "knn": build_knn,
    "xgboost": build_xgboost,
    "lightgbm": build_lightgbm,
}


def build_model(
    X: np.ndarray,
    y: np.ndarray,
    method: str = "random_forest",
    task: str = "regression",
    **kwargs,
) -> NIRModelWrapper:
    """Build and train any supported model by name.

    This is a unified entry point for model construction.  For model-specific
    parameters, call the dedicated ``build_*`` functions directly.

    Parameters
    ----------
    X : ndarray, shape ``(n_samples, n_features)``
        Training spectral data.
    y : ndarray, shape ``(n_samples,)``
        Target values.
    method : str, default ``"random_forest"``
        One of ``"svm"``, ``"random_forest"``, ``"knn"``, ``"xgboost"``,
        ``"lightgbm"``.
    task : str, default ``"regression"``
        ``"regression"`` or ``"classification"``.
    **kwargs
        Additional keyword arguments passed to the specific model constructor.

    Returns
    -------
    NIRModelWrapper
        Trained model with ``.model_`` and ``.predict()``.

    Raises
    ------
    ValueError
        If *method* is not recognised.
    """
    func = _BUILD_FUNCS.get(method)
    if func is None:
        raise ValueError(
            f"Unknown method: {method!r}. "
            f"Available: {', '.join(sorted(_BUILD_FUNCS))}"
        )
    return func(X, y, task=task, **kwargs)

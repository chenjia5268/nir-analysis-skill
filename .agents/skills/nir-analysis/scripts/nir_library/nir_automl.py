"""
nir_automl.py — Automated Pipeline Search + Predefined Templates for NIR Spectroscopy.

Provides three key capabilities:

1. **Predefined Pipeline Templates** — ready-to-use configs for common NIR tasks
   (quantitative, classification, deep learning).

2. **Automatic Pipeline Search** — evaluates preprocessing × model combinations
   via cross-validation and selects the best-performing pipeline.

3. **Pipeline Comparison** — compare arbitrary pipeline configs side by side.

All pipelines use sklearn's ``Pipeline`` for composable preprocessing and
``cross_val_score`` for evaluation.
"""

from __future__ import annotations

import copy
import itertools
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

# ── Import NIR preprocessing transformers ────────────────────────────
try:  # Package import
    from .nir_preprocessing import MSCTransformer, SGTransformer, SNVTransformer
except ImportError:  # Direct module import for standalone use
    from nir_preprocessing import MSCTransformer, SGTransformer, SNVTransformer


# ═══════════════════════════════════════════════════════════════════════════════
# Internal: PLS-DA Wrapper for sklearn Pipeline compatibility
# ═══════════════════════════════════════════════════════════════════════════════


class _PLSDAWrapper(BaseEstimator, ClassifierMixin):
    """PLS Discriminant Analysis wrapper for sklearn Pipeline compatibility.

    Encodes class labels, fits ``PLSRegression`` on dummy-coded responses,
    and decodes predictions back to original label space.

    Parameters
    ----------
    n_components : int, default 10
        Number of PLS components.
    """

    def __init__(self, n_components: int = 10):
        self.n_components = n_components

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_PLSDAWrapper":
        """Fit the PLS-DA model.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data.
        y : ndarray of shape (n_samples,)
            Class labels (may be strings or integers).

        Returns
        -------
        self : _PLSDAWrapper
        """
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.preprocessing import LabelBinarizer, LabelEncoder

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self._label_encoder = LabelEncoder()
        y_int = self._label_encoder.fit_transform(y)
        self._classes_ = self._label_encoder.classes_
        self._n_classes = len(self._classes_)

        self._label_binarizer = LabelBinarizer()
        y_dummy = self._label_binarizer.fit_transform(y_int)
        if y_dummy.ndim == 1:
            y_dummy = y_dummy.reshape(-1, 1)

        n = min(self.n_components, X.shape[1], X.shape[0] - 1)
        n = max(1, n)
        self.n_components_ = n

        self._plsr = PLSRegression(n_components=n)
        self._plsr.fit(X, y_dummy)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Test data.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels.
        """
        X = np.asarray(X, dtype=float)
        y_scores = self._plsr.predict(X)

        if self._n_classes == 2:
            if y_scores.ndim == 2 and y_scores.shape[1] == 1:
                y_scores = y_scores.ravel()
            y_int = (y_scores > 0.5).astype(int)
        else:
            if y_scores.ndim == 1:
                y_scores = y_scores.reshape(-1, 1)
            y_int = np.argmax(y_scores, axis=1)

        return self._label_encoder.inverse_transform(y_int)


# ═══════════════════════════════════════════════════════════════════════════════
# Preprocessing step definitions
# ═══════════════════════════════════════════════════════════════════════════════

_PREPROCESSING_STEPS: Dict[Optional[str], List[Tuple[str, Any]]] = {
    None: [],
    "SNV": [("snv", SNVTransformer())],
    "MSC": [("msc", MSCTransformer())],
    "SG": [("sg", SGTransformer(window_length=11, polyorder=2, deriv=0))],
    "1st-Deriv": [
        ("deriv1", SGTransformer(window_length=11, polyorder=2, deriv=1))
    ],
    "SNV+SG": [
        ("snv", SNVTransformer()),
        ("sg", SGTransformer(window_length=11, polyorder=2, deriv=0)),
    ],
    "MSC+SG": [
        ("msc", MSCTransformer()),
        ("sg", SGTransformer(window_length=11, polyorder=2, deriv=0)),
    ],
    "SG+1st-Deriv": [
        ("sg", SGTransformer(window_length=11, polyorder=2, deriv=0)),
        ("deriv1", SGTransformer(window_length=11, polyorder=2, deriv=1)),
    ],
}

_PREPROCESSING_NAMES: List[Optional[str]] = [
    None,
    "SNV",
    "MSC",
    "SG",
    "1st-Deriv",
    "SNV+SG",
    "MSC+SG",
    "SG+1st-Deriv",
]

_AUTO_ML_MODELS: List[str] = [
    "PLSR",
    "PCR",
    "RandomForest",
    "SVM",
    "k-NN",
]

_DEFAULT_MODEL_PARAMS: Dict[str, Dict[str, Any]] = {
    "PLSR": {"n_components": 10},
    "PCR": {"n_components": 10},
    "RandomForest": {"n_estimators": 100},
    "SVM": {},
    "k-NN": {"n_neighbors": 5},
}


# ═══════════════════════════════════════════════════════════════════════════════
# Model builders
# ═══════════════════════════════════════════════════════════════════════════════


def _build_model(
    model_name: str,
    task: str = "regression",
    params: Optional[Dict[str, Any]] = None,
) -> Any:
    """Build an sklearn-compatible estimator.

    Parameters
    ----------
    model_name : str
        One of ``"PLSR"``, ``"PCR"``, ``"RandomForest"``, ``"SVM"``, ``"k-NN"``.
    task : str, default ``"regression"``
        ``"regression"`` or ``"classification"``.
    params : dict, optional
        Model-specific parameters.  Falls back to ``_DEFAULT_MODEL_PARAMS``.

    Returns
    -------
    estimator
        An sklearn-compatible estimator suitable for use in a Pipeline.
    """
    if params is None:
        params = dict(_DEFAULT_MODEL_PARAMS.get(model_name, {}))

    if model_name == "PLSR":
        if task == "regression":
            from sklearn.cross_decomposition import PLSRegression
            n = params.get("n_components", 10)
            return PLSRegression(n_components=n)
        else:
            n = params.get("n_components", 10)
            return _PLSDAWrapper(n_components=n)

    elif model_name == "PCR":
        from sklearn.decomposition import PCA
        n = params.get("n_components", 10)
        if task == "regression":
            from sklearn.linear_model import LinearRegression
            return Pipeline(
                [("pca", PCA(n_components=n)), ("lr", LinearRegression())]
            )
        else:
            from sklearn.linear_model import LogisticRegression
            return Pipeline(
                [
                    ("pca", PCA(n_components=n)),
                    ("lr", LogisticRegression(max_iter=1000)),
                ]
            )

    elif model_name == "RandomForest":
        from sklearn.ensemble import (
            RandomForestClassifier,
            RandomForestRegressor,
        )
        n = params.get("n_estimators", 100)
        extra = {k: v for k, v in params.items() if k != "n_estimators"}
        if task == "regression":
            return RandomForestRegressor(n_estimators=n, **extra)
        else:
            return RandomForestClassifier(n_estimators=n, **extra)

    elif model_name == "SVM":
        from sklearn.svm import SVC, SVR
        if task == "regression":
            return SVR(**params)
        else:
            return SVC(**params)

    elif model_name == "k-NN":
        from sklearn.neighbors import (
            KNeighborsClassifier,
            KNeighborsRegressor,
        )
        n = params.get("n_neighbors", 5)
        extra = {k: v for k, v in params.items() if k != "n_neighbors"}
        if task == "regression":
            return KNeighborsRegressor(n_neighbors=n, **extra)
        else:
            return KNeighborsClassifier(n_neighbors=n, **extra)

    else:
        raise ValueError(
            f"Unknown model: {model_name!r}. "
            f"Available: {', '.join(_AUTO_ML_MODELS)}"
        )


def _make_automl_cv(
    X: np.ndarray,
    y: np.ndarray,
    *,
    task: str,
    cv: Any,
    random_state: Optional[int],
    groups: Optional[np.ndarray],
) -> Any:
    """Return an explicit, reproducible and optionally group-aware splitter."""
    if not isinstance(cv, int):
        return cv
    if cv < 2:
        raise ValueError("cv must be at least 2")

    groups_in = None if groups is None else np.asarray(groups)
    if groups_in is not None:
        if len(groups_in) != len(y):
            raise ValueError("groups must have one value per sample")
        n_groups = len(np.unique(groups_in))
        if cv > n_groups:
            raise ValueError(f"cv={cv} exceeds the number of groups ({n_groups})")
        if task == "classification":
            return StratifiedGroupKFold(
                n_splits=cv, shuffle=True, random_state=random_state
            )
        return GroupKFold(n_splits=cv)

    if task == "classification":
        _, counts = np.unique(y, return_counts=True)
        min_count = int(counts.min())
        if cv > min_count:
            raise ValueError(
                f"cv={cv} exceeds the smallest class size ({min_count})"
            )
        return StratifiedKFold(
            n_splits=cv, shuffle=True, random_state=random_state
        )
    return KFold(n_splits=cv, shuffle=True, random_state=random_state)


# ═══════════════════════════════════════════════════════════════════════════════
# Predefined Pipeline Templates
# ═══════════════════════════════════════════════════════════════════════════════

_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "nir_quantitative_default": {
        "description": (
            "Default template for quantitative NIR analysis (regression). "
            "SNV + Savitzky-Golay smoothing → PLSR with 10-fold CV."
        ),
        "preprocessing_steps": [
            ("snv", SNVTransformer()),
            ("sg", SGTransformer(window_length=11, polyorder=2, deriv=0)),
        ],
        "model_config": {
            "type": "PLSR",
            "params": {"n_components": 10},
            "task": "regression",
        },
        "cv": 10,
    },
    "nir_classification_default": {
        "description": (
            "Default template for NIR classification. "
            "MSC + 1st-derivative (SG) → PLS-DA."
        ),
        "preprocessing_steps": [
            ("msc", MSCTransformer()),
            ("deriv1", SGTransformer(window_length=11, polyorder=2, deriv=1)),
        ],
        "model_config": {
            "type": "PLSR",
            "params": {"n_components": 10},
            "task": "classification",
        },
        "cv": 5,
    },
    "nir_deep_learning_default": {
        "description": (
            "Default template for deep learning on NIR spectra. "
            "SNV → 1D-CNN (requires PyTorch). Falls back to PLSR if "
            "PyTorch is not available."
        ),
        "preprocessing_steps": [
            ("snv", SNVTransformer()),
        ],
        "model_config": {
            "type": "cnn1d",
            "params": {"epochs": 50, "lr": 0.001},
            "task": "regression",
            "fallback": {
                "type": "PLSR",
                "params": {"n_components": 10},
            },
        },
        "cv": 5,
        "requires": "torch",
    },
}


def get_pipeline_template(name: str = "nir_quantitative_default") -> Dict[str, Any]:
    """Get a predefined pipeline template configuration.

    Parameters
    ----------
    name : str, default ``"nir_quantitative_default"``
        Template name.  See :func:`list_templates` for available options.

    Returns
    -------
    template : dict
        Dictionary with keys:

        * ``'preprocessing_steps'`` — list of ``(step_name, transformer)`` tuples
        * ``'model_config'`` — dict with ``'type'``, ``'params'``, ``'task'``
        * ``'description'`` — human-readable description
        * ``'cv'`` — recommended CV folds
        * ``'requires'`` (optional) — required dependency

    Raises
    ------
    ValueError
        If *name* is not a recognised template.
    """
    if name not in _TEMPLATES:
        raise ValueError(
            f"Unknown template: {name!r}. "
            f"Available: {', '.join(sorted(_TEMPLATES))}"
        )
    return dict(_TEMPLATES[name])


def list_templates() -> List[Dict[str, str]]:
    """List all available pipeline templates.

    Returns
    -------
    templates : list of dict
        Each dict has ``'name'`` and ``'description'`` keys.
    """
    return [
        {"name": name, "description": info["description"]}
        for name, info in _TEMPLATES.items()
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# Automatic Pipeline Search
# ═══════════════════════════════════════════════════════════════════════════════


def auto_optimize(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    time_budget: int = 300,
    n_trials: int = 50,
    verbose: bool = True,
    scoring: Optional[str] = None,
    cv: Any = 5,
    random_state: Optional[int] = 42,
    groups: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Automatically search for the best pipeline (preprocessing + model).

    Evaluates combinations of preprocessing methods and model types using
    cross-validation and returns the best-performing pipeline.

    Search space::

        Preprocessing: None, SNV, MSC, SG, 1st-Deriv, SNV+SG, MSC+SG, SG+1st-Deriv
        Models:        PLSR, PCR, RandomForest, SVM, k-NN

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Spectral data.
    y : ndarray of shape (n_samples,)
        Target values.
    task : str, default ``"regression"``
        ``"regression"`` or ``"classification"``.
    time_budget : int, default 300
        Maximum search time in seconds.
    n_trials : int, default 50
        Maximum number of combinations to evaluate (random subset if fewer
        than total combinations).
    verbose : bool, default True
        Print progress during search.
    scoring : str, optional
        sklearn scoring name. Defaults to R2 for regression and balanced
        accuracy for classification.
    cv : int or splitter, default=5
        Cross-validation definition. Integer values create an explicit
        shuffled KFold/StratifiedKFold splitter.
    random_state : int, optional, default=42
        Seed used for candidate sampling, fold generation and random forests.
    groups : ndarray, optional
        Group identifiers. When supplied, group-aware folds are used and the
        groups are passed to cross-validation.

    Returns
    -------
    result : dict with keys:

        * ``'best_pipeline'`` — fitted ``sklearn.Pipeline`` object
        * ``'best_preprocessing'`` — str name of best preprocessing
        * ``'best_model'`` — str name of best model
        * ``'best_score'`` — float (best cross-validation score)
        * ``'comparison_table'`` — list of dicts with all tested combos
        * ``'all_results'`` — nested dict ``{model: {prep: {...}}}``
        * ``'runtime'`` — float, seconds spent
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    t_start = time.time()

    if task not in {"regression", "classification"}:
        raise ValueError("task must be 'regression' or 'classification'")
    if scoring is None:
        scoring = "r2" if task == "regression" else "balanced_accuracy"
    cv_splitter = _make_automl_cv(
        X,
        y,
        task=task,
        cv=cv,
        random_state=random_state,
        groups=groups,
    )

    # Build list of all preprocessing × model combinations
    all_combinations = list(
        itertools.product(_PREPROCESSING_NAMES, _AUTO_ML_MODELS)
    )

    # Estimate how many combos we can reasonably test
    estimated_time_per_combo = max(
        0.5, (X.shape[0] * X.shape[1]) / 5000.0
    )
    max_combos_by_time = max(1, int(time_budget / estimated_time_per_combo))

    # Constrain by n_trials and time_budget
    n_candidates = min(
        len(all_combinations), n_trials, max_combos_by_time
    )
    if n_candidates < len(all_combinations):
        rng = np.random.RandomState(random_state)
        indices = rng.choice(
            len(all_combinations), size=n_candidates, replace=False
        )
        combinations = [all_combinations[i] for i in indices]
    else:
        combinations = all_combinations

    results: Dict[str, Dict[str, Any]] = {}
    comparison_table: List[Dict[str, Any]] = []

    best_score = -np.inf
    best_preprocessing: Optional[str] = None
    best_model_name: Optional[str] = None
    best_pipeline: Optional[Pipeline] = None

    n_tested = 0
    n_attempted = 0
    n_total = len(combinations)

    if verbose:
        _task_str = f"task={task!r}, scoring={scoring}"
        print(f"[auto_optimize] Testing up to {n_total} combinations "
              f"({_task_str})")
        print(f"[auto_optimize] Time budget: {time_budget}s | "
              f"n_trials: {n_trials}")
        print("-" * 65)

    for prep_name, model_name in combinations:
        # ── Check time budget ─────────────────────────────────────────
        elapsed = time.time() - t_start
        if elapsed >= time_budget:
            if verbose:
                print(f"[auto_optimize] Time budget exhausted after "
                      f"{n_tested} combinations ({elapsed:.1f}s)")
            break

        try:
            n_attempted += 1
            # Build pipeline
            prep_steps = _PREPROCESSING_STEPS[prep_name]
            model_params: Optional[Dict[str, Any]] = None
            if model_name == "RandomForest":
                model_params = {
                    **_DEFAULT_MODEL_PARAMS[model_name],
                    "random_state": random_state,
                }
            estimator = _build_model(
                model_name, task=task, params=model_params
            )
            steps = list(prep_steps) + [("model", estimator)]
            pipeline = Pipeline(steps)

            # Cross-validation
            scores = cross_val_score(
                pipeline,
                X,
                y,
                cv=cv_splitter,
                scoring=scoring,
                n_jobs=1,
                groups=groups,
            )
            mean_score = float(np.mean(scores))
            std_score = float(np.std(scores))

            n_tested += 1

            # Store
            prep_label = prep_name if prep_name is not None else "None"
            results.setdefault(model_name, {})[prep_label] = {
                "status": "ok",
                "score": mean_score,
                "std": std_score,
            }

            comparison_table.append({
                "preprocessing": prep_label,
                "model": model_name,
                "status": "ok",
                "score": round(mean_score, 4),
                "std": round(std_score, 4),
            })

            if verbose:
                print(
                    f"  [{n_tested:3d}/{n_total}] "
                    f"{prep_label:>12s} + {model_name:>12s}: "
                    f"{scoring}={mean_score:.4f} ± {std_score:.4f}"
                )

            # Track best
            if mean_score > best_score:
                best_score = mean_score
                best_preprocessing = prep_label
                best_model_name = model_name

                # Refit best on full data
                try:
                    best_pipeline = clone(pipeline)
                    best_pipeline.fit(X, y)
                except Exception:
                    best_pipeline = None

        except Exception as exc:
            prep_label = prep_name if prep_name is not None else "None"
            msg = str(exc).replace("\n", " ")[:160]
            failure = {
                "preprocessing": prep_label,
                "model": model_name,
                "status": "failed",
                "score": None,
                "std": None,
                "error": msg,
            }
            comparison_table.append(failure)
            results.setdefault(model_name, {})[prep_label] = {
                "status": "failed",
                "error": msg,
            }
            if verbose:
                print(
                    f"  [  -] {prep_label:>12s} + {model_name:>12s}: "
                    f"SKIP ({msg})"
                )
            continue

    # Sort comparison table by score descending
    comparison_table.sort(
        key=lambda x: (
            x.get("status") == "ok",
            x.get("score") if x.get("score") is not None else -np.inf,
        ),
        reverse=True,
    )

    runtime = time.time() - t_start

    if verbose:
        n_ok = sum(row.get("status") == "ok" for row in comparison_table)
        print("-" * 65)
        print(
            f"[auto_optimize] Done. "
            f"Tested {n_ok} combos in {runtime:.1f}s."
        )
        if best_model_name is not None:
            print(
                f"  Best: {best_preprocessing} + {best_model_name} "
                f"({scoring}={best_score:.4f})"
            )

    return {
        "best_pipeline": best_pipeline,
        "best_preprocessing": best_preprocessing,
        "best_model": best_model_name,
        "best_score": best_score,
        "comparison_table": comparison_table,
        "all_results": results,
        "runtime": runtime,
        "scoring": scoring,
        "cv": cv,
        "random_state": random_state,
        "n_attempted": n_attempted,
        "n_succeeded": n_tested,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline Comparison
# ═══════════════════════════════════════════════════════════════════════════════


def compare_pipelines(
    X: np.ndarray,
    y: np.ndarray,
    pipelines: List[Dict[str, Any]],
    task: str = "regression",
    cv: int = 5,
    scoring: Optional[str] = None,
    random_state: Optional[int] = 42,
    groups: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compare multiple pipeline configurations side by side.

    Each configuration specifies a preprocessing method, a model type, and
    optional model parameters.  All pipelines are evaluated with the same
    cross-validation strategy.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Spectral data.
    y : ndarray of shape (n_samples,)
        Target values.
    pipelines : list of dict
        Each dict must have keys:
        * ``'name'`` — str, human-readable label
        * ``'preprocessing'`` — str or None (one of the recognised names)
        * ``'model'`` — str (one of the recognised model names)
        * ``'params'`` — dict, optional (model parameters)
    task : str, default ``"regression"``
        ``"regression"`` or ``"classification"``.
    cv : int, default 5
        Number of cross-validation folds.
    scoring : str, optional
        sklearn scoring name. Defaults to R2 or balanced accuracy.
    random_state : int, optional, default=42
        Seed for fold generation and random estimators.
    groups : ndarray, optional
        Optional group identifiers kept intact across folds.

    Returns
    -------
    result : dict with keys:

        * ``'results'`` — list of per-pipeline result dicts
        * ``'best'`` — str name of best pipeline
        * ``'table'`` — simplified comparison table (list of dicts)
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    if task not in {"regression", "classification"}:
        raise ValueError("task must be 'regression' or 'classification'")
    if scoring is None:
        scoring = "r2" if task == "regression" else "balanced_accuracy"
    cv_splitter = _make_automl_cv(
        X,
        y,
        task=task,
        cv=cv,
        random_state=random_state,
        groups=groups,
    )

    results_list: List[Dict[str, Any]] = []
    best_score = -np.inf
    best_name: Optional[str] = None

    for config in pipelines:
        name = config.get("name", "unnamed")
        prep_name = config.get("preprocessing", None)
        model_name = config.get("model", "PLSR")
        params = config.get("params", {})
        if model_name == "RandomForest" and "random_state" not in params:
            params = {**params, "random_state": random_state}

        try:
            # Build pipeline
            prep_steps = list(
                _PREPROCESSING_STEPS.get(prep_name, [])
            )
            estimator = _build_model(model_name, task=task, params=params)
            steps = prep_steps + [("model", estimator)]
            pipeline = Pipeline(steps)

            # Cross-validation
            scores = cross_val_score(
                pipeline,
                X,
                y,
                cv=cv_splitter,
                scoring=scoring,
                n_jobs=1,
                groups=groups,
            )
            mean_score = float(np.mean(scores))
            std_score = float(np.std(scores))

            # Refit on full data
            pipeline.fit(X, y)

            entry: Dict[str, Any] = {
                "name": name,
                "preprocessing": prep_name if prep_name else "None",
                "model": model_name,
                "score": mean_score,
                "std": std_score,
                "pipeline": pipeline,
                "status": "ok",
            }
            results_list.append(entry)

            if mean_score > best_score:
                best_score = mean_score
                best_name = name

        except Exception as exc:
            msg = str(exc).replace("\n", " ")[:120]
            results_list.append({
                "name": name,
                "preprocessing": str(prep_name),
                "model": model_name,
                "score": -np.inf,
                "std": 0.0,
                "pipeline": None,
                "status": "failed",
                "error": msg,
            })

    # Sort by score descending
    results_list.sort(key=lambda x: x["score"], reverse=True)

    # Build simplified table
    table = [
        {
            "name": r["name"],
            "preprocessing": r["preprocessing"],
            "model": r["model"],
            "score": round(r["score"], 4),
            "std": round(r["std"], 4),
            "status": r["status"],
            **({"error": r["error"]} if "error" in r else {}),
        }
        for r in results_list
    ]

    # Update best if not already set
    return {
        "results": results_list,
        "best": best_name,
        "table": table,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Reporting
# ═══════════════════════════════════════════════════════════════════════════════


def pipeline_report(
    result: Dict[str, Any],
    format: str = "text",
) -> Union[str, Dict[str, Any]]:
    """Format an ``auto_optimize`` result as a human-readable report.

    Parameters
    ----------
    result : dict
        Return value of :func:`auto_optimize`.
    format : str, default ``"text"``
        ``"text"`` for a formatted string, ``"dict"`` for the raw dict.

    Returns
    -------
    report : str or dict
        Formatted report.
    """
    if format == "dict":
        return result

    lines: List[str] = []
    lines.append("=" * 65)
    lines.append("  NIR AutoML — Pipeline Optimization Report")
    lines.append("=" * 65)

    if result.get("best_model") is not None:
        lines.append(f"  Best preprocessing : {result['best_preprocessing']}")
        lines.append(f"  Best model         : {result['best_model']}")
        lines.append(f"  Best CV score      : {result['best_score']:.4f}")
    else:
        lines.append("  No successful pipelines found.")

    lines.append(f"  Runtime            : {result.get('runtime', 0):.1f} s")
    lines.append(f"  Combinations tested: {len(result.get('comparison_table', []))}")
    lines.append("")

    table = result.get("comparison_table", [])
    if table:
        header = f"{'Preprocessing':>15s}  {'Model':>15s}  {'Score':>8s}  {'Std':>8s}"
        lines.append(header)
        lines.append("-" * 55)
        for entry in table:
            if entry.get("status", "ok") == "ok":
                lines.append(
                    f"{entry['preprocessing']:>15s}  {entry['model']:>15s}  "
                    f"{entry['score']:<8.4f}  {entry['std']:<8.4f}"
                )
            else:
                error = entry.get("error", "unknown error")
                lines.append(
                    f"{entry['preprocessing']:>15s}  {entry['model']:>15s}  "
                    f"{'FAILED':>8s}  {error}"
                )

    lines.append("=" * 65)
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# Options
# ═══════════════════════════════════════════════════════════════════════════════


def get_auto_optimize_options() -> Dict[str, Any]:
    """Get available options for :func:`auto_optimize`.

    Returns
    -------
    options : dict
        Describes preprocessing methods, model types, default parameters,
        and search strategies.
    """
    prep_descriptions = {}
    for name in _PREPROCESSING_NAMES:
        if name is None:
            prep_descriptions["None"] = "No preprocessing"
        else:
            step_names = [s[0] for s in _PREPROCESSING_STEPS[name]]
            prep_descriptions[name] = " → ".join(step_names)

    model_descriptions = {}
    for name in _AUTO_ML_MODELS:
        params = dict(_DEFAULT_MODEL_PARAMS.get(name, {}))
        param_str = ", ".join(f"{k}={v}" for k, v in params.items())
        model_descriptions[name] = param_str if param_str else "default params"

    return {
        "preprocessing": prep_descriptions,
        "models": {
            name: {
                "default_params": dict(_DEFAULT_MODEL_PARAMS.get(name, {})),
                "description": desc,
            }
            for name, desc in model_descriptions.items()
        },
        "search_strategies": {
            "exhaustive": "Test all preprocessing × model combinations",
            "sampled": "Random subset when n_trials < total combinations",
        },
        "scoring": {
            "regression": "r2 (coefficient of determination)",
            "classification": "accuracy (fraction of correct predictions)",
        },
        "templates": list_templates(),
    }

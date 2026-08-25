"""
nir_model_evaluate.py — Model Evaluation + Cross-Validation for NIR Spectroscopy.

Provides a unified API for:
  - Regression metrics (R², RMSE, RPD, RER, SEP, Bias, Slope, MAE, MAPE)
  - Classification metrics (Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC)
  - Cross-validation (KFold, LOO, Repeated KFold, Venetian Blinds, Nested CV)
  - Model comparison (side-by-side metrics, paired t-test)
  - Formatted reporting

All functions accept / return numpy ndarray. sklearn.metrics is used as the
backend, with NIR-specific additions (RPD, RER, SEP).
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import stats as sp_stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    LeaveOneGroupOut,
    LeaveOneOut,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
)


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  Utility helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _to_1d(arr: Any, name: str = "array") -> np.ndarray:
    """Convert input to 1-D numpy ndarray, raveling if needed."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 0:
        raise ValueError(f"{name} must be 1-D, got scalar")
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    return arr


def _check_y_true_pred(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate and reshape y_true and y_pred to 1-D of equal length."""
    y_t = _to_1d(y_true, "y_true")
    y_p = _to_1d(y_pred, "y_pred")
    if len(y_t) != len(y_p):
        raise ValueError(
            f"y_true ({len(y_t)}) and y_pred ({len(y_p)}) must have same length"
        )
    if len(y_t) < 3:
        raise ValueError(
            f"Need at least 3 samples, got {len(y_t)}"
        )
    return y_t, y_p


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  Regression metrics
# ═══════════════════════════════════════════════════════════════════════════════

__REGRESSION_METRICS: Dict[str, Dict[str, Any]] = {
    "r2": {
        "description": "Coefficient of determination (R2). 1.0 = perfect.",
        "requires": "none",
    },
    "rmse": {
        "description": "Root Mean Square Error.",
        "requires": "none",
    },
    "rmsep": {
        "description": "Root Mean Square Error of Prediction (alias for rmse on test sets).",
        "requires": "none",
    },
    "rmscv": {
        "description": "Root Mean Square Error of Cross-Validation (use in CV context).",
        "requires": "none",
    },
    "rpd": {
        "description": "Ratio of Performance to Deviation = std(y_true) / RMSE. >3 excellent.",
        "requires": "none",
    },
    "rer": {
        "description": "Range Error Ratio = (max-min) / RMSE. Higher is better.",
        "requires": "none",
    },
    "sep": {
        "description": "Standard Error of Prediction = sqrt(SSE / (n-1)).",
        "requires": "none",
    },
    "bias": {
        "description": "Mean prediction error = mean(y_pred - y_true). Zero is ideal.",
        "requires": "none",
    },
    "slope": {
        "description": "Slope of y_pred = a * y_true + b linear fit.",
        "requires": "none",
    },
    "mae": {
        "description": "Mean Absolute Error.",
        "requires": "none",
    },
    "mape": {
        "description": "Mean Absolute Percentage Error.",
        "requires": "none",
    },
}


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute regression evaluation metrics for NIR spectroscopy.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        True target values.
    y_pred : ndarray of shape (n_samples,)
        Predicted target values.
    metrics : list of str, optional
        Metric names to compute. If None, all available metrics are returned.
        See ``get_evaluation_options("regression")`` for valid names.

    Returns
    -------
    results : dict
        Mapping from metric name to computed value (float or string-formatted).
        Keys include both raw floats (e.g. ``"r2"`` → 0.95) and
        string-formatted versions (e.g. ``"r2_str"`` → "0.9500").
    """
    y_t, y_p = _check_y_true_pred(y_true, y_pred)

    if metrics is None:
        metrics = list(__REGRESSION_METRICS.keys())

    results: Dict[str, Any] = {}
    n = len(y_t)
    prediction_errors = y_p - y_t
    sse = np.sum(prediction_errors ** 2)
    rmse_val = float(np.sqrt(sse / n))
    bias_val = float(np.mean(prediction_errors))

    for m in metrics:
        m_lower = m.lower().strip()
        key = m_lower

        if key == "r2":
            results[key] = float(r2_score(y_t, y_p))
        elif key == "rmse":
            results[key] = rmse_val
        elif key == "rmsep":
            results[key] = rmse_val
        elif key == "rmscv":
            results[key] = rmse_val
        elif key == "rpd":
            std_y = float(np.std(y_t, ddof=1))
            results[key] = std_y / rmse_val if rmse_val > 1e-15 else float("inf")
        elif key == "rer":
            y_range = float(np.ptp(y_t))
            results[key] = y_range / rmse_val if rmse_val > 1e-15 else float("inf")
        elif key == "sep":
            results[key] = (
                float(np.sqrt(np.sum((prediction_errors - bias_val) ** 2) / (n - 1)))
                if n > 1
                else float("inf")
            )
        elif key == "bias":
            results[key] = bias_val
        elif key == "slope":
            A = np.vstack([y_t, np.ones_like(y_t)]).T
            slope, _intercept = np.linalg.lstsq(A, y_p, rcond=None)[0]
            results[key] = float(slope)
        elif key == "mae":
            results[key] = float(mean_absolute_error(y_t, y_p))
        elif key == "mape":
            mask = np.abs(y_t) > 1e-15
            if mask.sum() < 3:
                results[key] = float("inf")
            else:
                results[key] = float(
                    np.mean(np.abs((y_t[mask] - y_p[mask]) / y_t[mask])) * 100.0
                )
        else:
            warnings.warn(f"Unknown regression metric '{m}', skipping")

    # Add string-formatted versions for all float values
    float_keys = [k for k, v in results.items() if isinstance(v, float)]
    for k in float_keys:
        if np.isfinite(results[k]):
            results[f"{k}_str"] = f"{results[k]:.4f}"
        else:
            results[f"{k}_str"] = "Inf"

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  Classification metrics
# ═══════════════════════════════════════════════════════════════════════════════


__CLASSIFICATION_METRICS: Dict[str, Dict[str, Any]] = {
    "accuracy": {
        "description": "Accuracy score (correct / total).",
        "requires": "none",
    },
    "balanced_accuracy": {
        "description": "Balanced accuracy (mean recall across classes).",
        "requires": "none",
    },
    "precision": {
        "description": "Precision (macro-averaged).",
        "requires": "none",
    },
    "recall": {
        "description": "Recall / sensitivity (macro-averaged).",
        "requires": "none",
    },
    "f1": {
        "description": "F1 score (macro-averaged).",
        "requires": "none",
    },
    "confusion_matrix": {
        "description": "Confusion matrix as 2-D array.",
        "requires": "none",
    },
    "roc_auc": {
        "description": "ROC-AUC score. Requires y_pred_proba.",
        "requires": "probabilities",
    },
    "classification_report": {
        "description": "Text classification report.",
        "requires": "none",
    },
}


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: Optional[np.ndarray] = None,
    labels: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Compute classification evaluation metrics.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        True class labels. Can be numeric or string.
    y_pred : ndarray of shape (n_samples,)
        Predicted class labels.
    y_pred_proba : ndarray of shape (n_samples, n_classes), optional
        Predicted class probabilities. Required for ROC-AUC.
    labels : list, optional
        Explicit list of class labels. If None, inferred from y_true.

    Returns
    -------
    results : dict
        Mapping from metric name to computed value.
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if len(y_t) != len(y_p):
        raise ValueError(
            f"y_true ({len(y_t)}) and y_pred ({len(y_p)}) must have same length"
        )
    if len(y_t) < 2:
        raise ValueError(f"Need at least 2 samples, got {len(y_t)}")

    results: Dict[str, Any] = {}

    # Determine unique classes
    unique_classes = np.unique(np.concatenate([y_t, y_p]))
    n_classes = len(unique_classes)

    # Accuracy
    results["accuracy"] = float(accuracy_score(y_t, y_p))
    results["accuracy_str"] = f"{results['accuracy']:.4f}"
    results["balanced_accuracy"] = float(balanced_accuracy_score(y_t, y_p))
    results["balanced_accuracy_str"] = f"{results['balanced_accuracy']:.4f}"

    # For binary or multi-class: macro-averaged precision, recall, f1
    try:
        results["precision"] = float(precision_score(y_t, y_p, average="macro", zero_division=0))
    except Exception:
        results["precision"] = float("nan")
    try:
        results["recall"] = float(recall_score(y_t, y_p, average="macro", zero_division=0))
    except Exception:
        results["recall"] = float("nan")
    try:
        results["f1"] = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    except Exception:
        results["f1"] = float("nan")

    results["precision_str"] = f"{results['precision']:.4f}" if np.isfinite(results["precision"]) else "NaN"
    results["recall_str"] = f"{results['recall']:.4f}" if np.isfinite(results["recall"]) else "NaN"
    results["f1_str"] = f"{results['f1']:.4f}" if np.isfinite(results["f1"]) else "NaN"

    # Confusion matrix
    results["confusion_matrix"] = confusion_matrix(y_t, y_p, labels=labels)
    results["confusion_matrix_plot_data"] = {
        "matrix": results["confusion_matrix"].tolist(),
        "labels": list(labels) if labels is not None else unique_classes.tolist(),
    }

    # ROC-AUC (requires probabilities)
    if y_pred_proba is not None:
        y_pp = np.asarray(y_pred_proba)
        try:
            if n_classes == 2:
                # For binary, use probabilities of the positive class
                if y_pp.ndim == 2 and y_pp.shape[1] >= 2:
                    results["roc_auc"] = float(roc_auc_score(y_t, y_pp[:, 1]))
                elif y_pp.ndim == 1:
                    results["roc_auc"] = float(roc_auc_score(y_t, y_pp))
                else:
                    results["roc_auc"] = float("nan")
            else:
                results["roc_auc"] = float(
                    roc_auc_score(y_t, y_pp, multi_class="ovr", labels=labels)
                )
            results["roc_auc_str"] = f"{results['roc_auc']:.4f}"
        except Exception:
            results["roc_auc"] = float("nan")
            results["roc_auc_str"] = "NaN"
    else:
        results["roc_auc"] = None
        results["roc_auc_str"] = "N/A"

    # Classification report text
    try:
        results["classification_report"] = classification_report(
            y_t, y_p, labels=labels, zero_division=0
        )
    except Exception:
        results["classification_report"] = ""

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  Unified evaluate dispatcher
# ═══════════════════════════════════════════════════════════════════════════════


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: Optional[List[str]] = None,
    task: str = "regression",
    y_pred_proba: Optional[np.ndarray] = None,
    labels: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Unified evaluation dispatcher.

    Parameters
    ----------
    y_true : ndarray
        True target / class values.
    y_pred : ndarray
        Predicted target / class values.
    metrics : list of str, optional
        Specific metrics to compute (regression only; classification always
        returns all metrics).
    task : str, default="regression"
        One of ``"regression"`` or ``"classification"``.
    y_pred_proba : ndarray, optional
        Predicted class probabilities (classification only).
    labels : list, optional
        Explicit class labels (classification only).

    Returns
    -------
    results : dict
        Evaluation metrics.

    Raises
    ------
    ValueError
        If ``task`` is not ``"regression"`` or ``"classification"``.
    """
    task = task.lower().strip()
    if task == "regression":
        return evaluate_regression(y_true, y_pred, metrics=metrics)
    elif task == "classification":
        return evaluate_classification(
            y_true, y_pred, y_pred_proba=y_pred_proba, labels=labels
        )
    else:
        raise ValueError(
            f"Unknown task '{task}'. Use 'regression' or 'classification'."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  Cross-validation
# ═══════════════════════════════════════════════════════════════════════════════


def _venetian_blinds_indices(
    n_samples: int, n_folds: int
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create Venetian Blinds (systematic) cross-validation splits.

    Every ``n_folds``-th sample is assigned to the test fold, cycling
    through 0, 1, ..., n_folds-1. This is a common NIR spectroscopy
    pattern for removing structured serial correlation.

    Parameters
    ----------
    n_samples : int
        Total number of samples.
    n_folds : int
        Number of folds (blinds).

    Returns
    -------
    splits : list of (train_idx, test_idx) tuples
    """
    indices = np.arange(n_samples)
    splits = []
    for i in range(n_folds):
        test_idx = indices[i::n_folds]
        train_idx = np.setdiff1d(indices, test_idx)
        splits.append((train_idx, test_idx))
    return splits


def _make_cv_splits(
    X: np.ndarray,
    y: np.ndarray,
    *,
    task: str,
    method: str,
    n_folds: int,
    n_repeats: int = 1,
    random_state: Optional[int] = None,
    groups: Optional[np.ndarray] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create validation splits with task- and group-aware safeguards."""
    n_samples = X.shape[0]
    if task not in {"regression", "classification"}:
        raise ValueError("task must be 'regression' or 'classification'")

    groups_in = None if groups is None else np.asarray(groups)
    if groups_in is not None and len(groups_in) != n_samples:
        raise ValueError("groups must have one value per sample")

    if method == "loo":
        if groups_in is None:
            return list(LeaveOneOut().split(X))
        return list(LeaveOneGroupOut().split(X, y, groups_in))

    if method == "venetian":
        if groups_in is not None:
            raise ValueError(
                "Venetian-blinds CV cannot keep replicate groups together; "
                "use method='kfold' with groups instead."
            )
        return _venetian_blinds_indices(n_samples, min(n_folds, n_samples))

    if method == "repeated" and groups_in is not None:
        raise ValueError(
            "Repeated group-aware CV is not implemented; use method='kfold' "
            "with groups or provide an external splitter."
        )

    if groups_in is not None:
        n_groups = len(np.unique(groups_in))
        if n_folds > n_groups:
            raise ValueError(
                f"n_folds={n_folds} exceeds the number of groups ({n_groups})"
            )
        if task == "classification":
            splitter = StratifiedGroupKFold(
                n_splits=n_folds, shuffle=True, random_state=random_state
            )
            return list(splitter.split(X, y, groups_in))
        splitter = GroupKFold(n_splits=n_folds)
        return list(splitter.split(X, y, groups_in))

    if n_folds > n_samples:
        raise ValueError(f"n_folds={n_folds} exceeds n_samples={n_samples}")

    if task == "classification":
        _, counts = np.unique(y, return_counts=True)
        min_count = int(counts.min())
        if n_folds > min_count:
            raise ValueError(
                f"n_folds={n_folds} exceeds the smallest class size ({min_count})"
            )
        if method == "repeated":
            splitter = RepeatedStratifiedKFold(
                n_splits=n_folds,
                n_repeats=n_repeats,
                random_state=random_state,
            )
        else:
            splitter = StratifiedKFold(
                n_splits=n_folds, shuffle=True, random_state=random_state
            )
        return list(splitter.split(X, y))

    if method == "repeated":
        splitter = RepeatedKFold(
            n_splits=n_folds,
            n_repeats=n_repeats,
            random_state=random_state,
        )
    else:
        splitter = KFold(
            n_splits=n_folds, shuffle=True, random_state=random_state
        )
    return list(splitter.split(X, y))


def cross_validate(
    model_builder: Callable[[np.ndarray, np.ndarray], Any],
    X: np.ndarray,
    y: np.ndarray,
    method: str = "kfold",
    n_folds: int = 5,
    task: str = "regression",
    metrics: Optional[List[str]] = None,
    return_predictions: bool = True,
    n_repeats: int = 5,
    inner_folds: int = 3,
    random_state: Optional[int] = None,
    groups: Optional[np.ndarray] = None,
    candidate_builders: Optional[Dict[str, Callable[[np.ndarray, np.ndarray], Any]]] = None,
    selection_metric: Optional[str] = None,
) -> Dict[str, Any]:
    """Cross-validate a model builder and return per-fold metrics.

    Parameters
    ----------
    model_builder : callable
        Function ``model_builder(X, y) -> model`` that returns a trained
        model with a ``.predict()`` method.
    X : ndarray of shape (n_samples, n_features)
        Feature matrix.
    y : ndarray of shape (n_samples,)
        Target values.
    method : str, default="kfold"
        Cross-validation strategy. One of:
        ``"kfold"``, ``"loo"``, ``"repeated"``, ``"venetian"``, ``"nested"``.
    n_folds : int, default=5
        Number of folds (for kfold, venetian, outer folds of nested).
    task : str, default="regression"
        ``"regression"`` or ``"classification"``.
    metrics : list of str, optional
        Metrics to compute per fold. If None, sensible defaults are used.
    return_predictions : bool, default=True
        Whether to return all concatenated predictions.
    n_repeats : int, default=5
        Number of repeats (for ``"repeated"`` method).
    inner_folds : int, default=3
        Inner fold count (for ``"nested"`` method).
    random_state : int, optional
        Random seed for reproducibility.
    groups : ndarray, optional
        Replicate, batch, subject or source identifiers. When provided, all
        samples from a group remain in the same fold.
    candidate_builders : dict, optional
        Required for ``method="nested"``. Mapping from candidate name to a
        trained-model builder. The inner loop selects one candidate per outer
        fold before evaluation on the locked outer test fold.
    selection_metric : str, optional
        Metric used for inner-loop selection. Defaults to the first requested
        metric (R2 for regression, balanced accuracy for classification).

    Returns
    -------
    result : dict
        ``per_fold_metrics`` — list of per-fold metric dicts.
        ``mean_metrics`` — dict of mean metrics across folds.
        ``std_metrics`` — dict of std metrics across folds.
        ``all_predictions`` — concatenated predictions (if return_predictions).
        ``method`` — the CV method used.
    """
    X = np.asarray(X, dtype=float)
    y_in = np.asarray(y)
    n_samples = X.shape[0]

    if n_samples < 2:
        raise ValueError(f"Need at least 2 samples, got {n_samples}")

    # Default metrics
    if metrics is None:
        if task == "regression":
            metrics = ["r2", "rmse", "rpd"]
        else:
            metrics = ["balanced_accuracy", "accuracy", "f1"]

    # Build splitter
    method = method.lower().strip()
    if method == "nested":
        if not candidate_builders or len(candidate_builders) < 2:
            raise ValueError(
                "Nested CV requires candidate_builders with at least two "
                "candidate pipelines or parameter settings."
            )
        return _nested_cross_validate(
            candidate_builders, X, y, task=task, metrics=metrics,
            outer_folds=n_folds, inner_folds=inner_folds,
            random_state=random_state, groups=groups,
            selection_metric=selection_metric,
        )
    elif method in {"kfold", "loo", "repeated", "venetian"}:
        splits = _make_cv_splits(
            X,
            y_in,
            task=task,
            method=method,
            n_folds=n_folds,
            n_repeats=n_repeats,
            random_state=random_state,
            groups=groups,
        )
    else:
        raise ValueError(
            f"Unknown CV method '{method}'. "
            f"Use: kfold, loo, repeated, venetian, nested"
        )

    # Run cross-validation
    per_fold: List[Dict[str, Any]] = []
    all_y_true: List[np.ndarray] = []
    all_y_pred: List[np.ndarray] = []

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y_in[train_idx], y_in[test_idx]

        try:
            model = model_builder(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred = np.asarray(y_pred).ravel()
        except Exception as exc:
            warnings.warn(f"Fold {fold_idx + 1} failed: {exc}")
            continue

        # Compute metrics for this fold
        n_test = len(test_idx)
        if n_test < 3:
            # Too few test samples for meaningful per-fold regression metrics
            # Accumulate predictions for overall evaluation
            all_y_true.append(y_test)
            all_y_pred.append(y_pred)
            fold_metrics: Dict[str, Any] = {
                "fold": fold_idx + 1,
                "n_train": len(train_idx),
                "n_test": n_test,
                "_skip": True,
            }
            if task == "regression":
                # Still compute bias and raw errors for accumulation
                residual = float(np.mean(y_pred) - float(np.mean(y_test))) if n_test >= 1 else 0.0
                fold_metrics["bias"] = residual
            per_fold.append(fold_metrics)
            continue

        if task == "regression":
            fold_metrics = evaluate_regression(y_test, y_pred, metrics=metrics)
        else:
            fold_metrics = evaluate_classification(y_test, y_pred)

        fold_metrics["fold"] = fold_idx + 1
        fold_metrics["n_train"] = len(train_idx)
        fold_metrics["n_test"] = n_test
        per_fold.append(fold_metrics)
        all_y_true.append(y_test)
        all_y_pred.append(y_pred)

    if len(per_fold) == 0:
        raise RuntimeError("All cross-validation folds failed.")

    # Compute mean and std across folds for float metrics
    # Collect keys from non-skipped folds only
    valid_folds = [f for f in per_fold if not f.get("_skip", False)]
    if len(valid_folds) > 0:
        float_keys = [
            k for k in valid_folds[0].keys()
            if isinstance(valid_folds[0][k], float) and k != "fold"
        ]
    else:
        float_keys = []
    mean_metrics: Dict[str, float] = {}
    std_metrics: Dict[str, float] = {}
    for k in float_keys:
        vals = [f[k] for f in valid_folds if np.isfinite(f.get(k, float("nan")))]
        if len(vals) > 0:
            mean_metrics[k] = float(np.mean(vals))
            std_metrics[k] = float(np.std(vals, ddof=1))
        else:
            mean_metrics[k] = float("nan")
            std_metrics[k] = float("nan")
    # Also compute overall metrics from accumulated predictions if we had skipped folds
    if len(valid_folds) == 0 and len(all_y_true) > 0:
        yt_all = np.concatenate(all_y_true)
        yp_all = np.concatenate(all_y_pred)
        if len(yt_all) >= 3:
            overall = (
                evaluate_regression(yt_all, yp_all, metrics=metrics)
                if task == "regression"
                else evaluate_classification(yt_all, yp_all)
            )
            for k, v in overall.items():
                if isinstance(v, float) and not k.endswith("_str"):
                    mean_metrics[k] = v
                    std_metrics[k] = float("nan")

    result: Dict[str, Any] = {
        "per_fold_metrics": per_fold,
        "mean_metrics": mean_metrics,
        "std_metrics": std_metrics,
        "method": method,
        "n_folds": len(per_fold),
    }

    if return_predictions and len(all_y_true) > 0:
        result["all_y_true"] = np.concatenate(all_y_true)
        result["all_y_pred"] = np.concatenate(all_y_pred)

    return result


def _metric_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    task: str,
    metric: str,
) -> float:
    """Return a single raw metric for inner-loop model selection."""
    metric = metric.lower().strip()
    if task == "classification":
        values = evaluate_classification(y_true, y_pred)
    else:
        values = evaluate_regression(y_true, y_pred, metrics=[metric])
    if metric not in values or not isinstance(values[metric], float):
        raise ValueError(f"Metric {metric!r} is not available for {task}")
    return float(values[metric])


def _selection_objective(metric: str, value: float) -> float:
    """Convert a reported metric to an objective that is always maximized."""
    metric = metric.lower().strip()
    if metric == "bias":
        return -abs(value)
    if metric in {"rmse", "rmsep", "rmscv", "sep", "mae", "mape"}:
        return -value
    return value


def _nested_cross_validate(
    candidate_builders: Dict[str, Callable[[np.ndarray, np.ndarray], Any]],
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    metrics: Optional[List[str]] = None,
    outer_folds: int = 5,
    inner_folds: int = 3,
    random_state: Optional[int] = None,
    groups: Optional[np.ndarray] = None,
    selection_metric: Optional[str] = None,
) -> Dict[str, Any]:
    """Nested cross-validation with genuine inner-loop candidate selection.

    Outer loop splits data into train/test.
    The inner loop compares candidate pipelines or parameter settings using
    only the outer training data. The selected candidate is then refitted on
    the complete outer training fold and evaluated once on the locked outer
    test fold.

    Parameters
    ----------
    candidate_builders : dict
        Mapping from candidate name to
        ``builder(X_train, y_train) -> fitted model``. At least two candidates
        are required.
    X : ndarray
        Feature matrix.
    y : ndarray
        Target values.
    task : str
        ``"regression"`` or ``"classification"``.
    metrics : list of str, optional
        Metrics to compute.
    outer_folds : int, default=5
        Number of outer folds.
    inner_folds : int, default=3
        Number of inner folds.
    random_state : int, optional
        Random seed.
    groups : ndarray, optional
        Group identifiers kept intact in both outer and inner folds.
    selection_metric : str, optional
        Inner-loop metric. Defaults to the first entry in ``metrics``.

    Returns
    -------
    result : dict
        Standard CV result dict with nested-specific ``inner_metrics``.
    """
    X = np.asarray(X, dtype=float)
    y_in = np.asarray(y)

    if metrics is None:
        metrics = (
            ["r2", "rmse"]
            if task == "regression"
            else ["balanced_accuracy", "accuracy", "f1"]
        )
    if len(candidate_builders) < 2:
        raise ValueError("Nested CV requires at least two candidate builders")
    selection_metric = (selection_metric or metrics[0]).lower().strip()
    groups_in = None if groups is None else np.asarray(groups)

    outer_splits = _make_cv_splits(
        X,
        y_in,
        task=task,
        method="kfold",
        n_folds=outer_folds,
        random_state=random_state,
        groups=groups_in,
    )
    per_fold: List[Dict[str, Any]] = []
    all_y_true: List[np.ndarray] = []
    all_y_pred: List[np.ndarray] = []
    inner_results: List[Dict[str, Any]] = []
    selected_candidates: List[str] = []

    for outer_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        X_outer_train = X[outer_train_idx]
        y_outer_train = y_in[outer_train_idx]
        X_outer_test = X[outer_test_idx]
        y_outer_test = y_in[outer_test_idx]

        inner_groups = None if groups_in is None else groups_in[outer_train_idx]
        inner_seed = None if random_state is None else random_state + outer_idx + 1
        inner_splits = _make_cv_splits(
            X_outer_train,
            y_outer_train,
            task=task,
            method="kfold",
            n_folds=inner_folds,
            random_state=inner_seed,
            groups=inner_groups,
        )

        candidate_scores: Dict[str, Dict[str, Any]] = {}
        best_name: Optional[str] = None
        best_objective = -np.inf

        for candidate_name, builder in candidate_builders.items():
            candidate_true: List[np.ndarray] = []
            candidate_pred: List[np.ndarray] = []
            error: Optional[str] = None
            for inner_train_idx, inner_val_idx in inner_splits:
                try:
                    inner_model = builder(
                        X_outer_train[inner_train_idx],
                        y_outer_train[inner_train_idx],
                    )
                    pred = np.asarray(
                        inner_model.predict(X_outer_train[inner_val_idx])
                    ).ravel()
                    candidate_true.append(y_outer_train[inner_val_idx])
                    candidate_pred.append(pred)
                except Exception as exc:
                    error = str(exc).replace("\n", " ")[:160]
                    break

            if error is not None or not candidate_true:
                candidate_scores[candidate_name] = {
                    "status": "failed",
                    "error": error or "no inner predictions",
                }
                continue

            inner_y_true = np.concatenate(candidate_true)
            inner_y_pred = np.concatenate(candidate_pred)
            raw_score = _metric_from_predictions(
                inner_y_true,
                inner_y_pred,
                task=task,
                metric=selection_metric,
            )
            objective = _selection_objective(selection_metric, raw_score)
            candidate_scores[candidate_name] = {
                "status": "ok",
                "score": raw_score,
            }
            if np.isfinite(objective) and objective > best_objective:
                best_objective = objective
                best_name = candidate_name

        if best_name is None:
            warnings.warn(f"Nested outer fold {outer_idx + 1}: all candidates failed")
            continue

        inner_results.append(
            {
                "outer_fold": outer_idx + 1,
                "selection_metric": selection_metric,
                "candidate_scores": candidate_scores,
                "selected_candidate": best_name,
            }
        )
        selected_candidates.append(best_name)

        # Refit the selected candidate on the full outer training fold.
        try:
            outer_model = candidate_builders[best_name](X_outer_train, y_outer_train)
            outer_pred = outer_model.predict(X_outer_test)
            outer_pred = np.asarray(outer_pred).ravel()
        except Exception as exc:
            warnings.warn(f"Nested outer fold {outer_idx + 1} failed: {exc}")
            continue

        n_outer_test = len(y_outer_test)
        if n_outer_test < 3:
            # Skip per-fold metrics for tiny test sets
            outer_metrics: Dict[str, Any] = {
                "fold": outer_idx + 1,
                "n_train": len(outer_train_idx),
                "n_test": n_outer_test,
                "_skip": True,
            }
            all_y_true.append(y_outer_test)
            all_y_pred.append(outer_pred)
            per_fold.append(outer_metrics)
            continue

        if task == "regression":
            outer_metrics = evaluate_regression(y_outer_test, outer_pred, metrics=metrics)
        else:
            outer_metrics = evaluate_classification(y_outer_test, outer_pred)

        outer_metrics["fold"] = outer_idx + 1
        outer_metrics["n_train"] = len(outer_train_idx)
        outer_metrics["n_test"] = n_outer_test
        outer_metrics["selected_candidate"] = best_name
        per_fold.append(outer_metrics)
        all_y_true.append(y_outer_test)
        all_y_pred.append(outer_pred)

    if len(per_fold) == 0:
        raise RuntimeError("All nested CV outer folds failed.")

    # Mean / std across outer folds (skip _skip folds)
    valid_outer = [f for f in per_fold if not f.get("_skip", False)]
    mean_metrics: Dict[str, float] = {}
    std_metrics: Dict[str, float] = {}
    if len(valid_outer) > 0:
        float_keys = [
            k for k in valid_outer[0].keys()
            if isinstance(valid_outer[0][k], float) and k != "fold"
        ]
        for k in float_keys:
            vals = [f[k] for f in valid_outer if np.isfinite(f.get(k, float("nan")))]
            if len(vals) > 0:
                mean_metrics[k] = float(np.mean(vals))
                std_metrics[k] = float(np.std(vals, ddof=1))
            else:
                mean_metrics[k] = float("nan")
                std_metrics[k] = float("nan")
    else:
        # All outer folds were skipped; compute from accumulated predictions
        if len(all_y_true) > 0:
            yt_all = np.concatenate(all_y_true)
            yp_all = np.concatenate(all_y_pred)
            if len(yt_all) >= 3:
                overall = (
                    evaluate_regression(yt_all, yp_all, metrics=metrics)
                    if task == "regression"
                    else evaluate_classification(yt_all, yp_all)
                )
                for k, v in overall.items():
                    if isinstance(v, float) and not k.endswith("_str"):
                        mean_metrics[k] = v
                        std_metrics[k] = float("nan")

    result: Dict[str, Any] = {
        "per_fold_metrics": per_fold,
        "mean_metrics": mean_metrics,
        "std_metrics": std_metrics,
        "method": "nested",
        "n_folds": len(per_fold),
        "inner_cv": {
            "inner_folds": inner_folds,
            "inner_results": inner_results,
            "selection_metric": selection_metric,
            "selected_candidates": selected_candidates,
        },
    }

    if all_y_true:
        result["all_y_true"] = np.concatenate(all_y_true)
        result["all_y_pred"] = np.concatenate(all_y_pred)

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  Model comparison
# ═══════════════════════════════════════════════════════════════════════════════


def compare_models(
    results_dict: Dict[str, Dict[str, np.ndarray]],
    metric: str = "r2",
    test: str = "ttest",
) -> Dict[str, Any]:
    """Compare multiple models side-by-side with optional statistical testing.

    Parameters
    ----------
    results_dict : dict of {name: {"y_true": ndarray, "y_pred": ndarray}}
        Dictionary mapping model names to their predictions. All models must
        have predictions on the same test set (same y_true).
    metric : str, default="r2"
        Metric to use for ranking and comparison. Must be a valid regression
        metric name from ``get_evaluation_options("regression")``.
    test : str, default="ttest"
        Statistical test to compare models. ``"ttest"`` for paired t-test.

    Returns
    -------
    comparison : dict
        ``comparison_table`` — dict of {model: {metric: value}} sorted by metric.
        ``best_model`` — name of the best model (highest metric for r2, lowest
        for rmse/mae).
        ``statistical_tests`` — {pair: {"t_stat": float, "p_value": float,
        "significant": bool}}.
    """
    if len(results_dict) < 2:
        raise ValueError("Need at least 2 models to compare.")

    # Extract reference y_true (assume all models evaluated on same test set)
    names = list(results_dict.keys())
    y_true = np.asarray(results_dict[names[0]]["y_true"])

    # Compute metric for each model
    metric_lower = metric.lower().strip()
    errors = {"rmse", "rmsep", "rmscv", "mae", "mape"}
    lower_is_better = metric_lower in errors

    model_scores: Dict[str, float] = {}
    full_metrics: Dict[str, Dict[str, Any]] = {}

    for name in names:
        y_pred = np.asarray(results_dict[name]["y_pred"])
        m = evaluate_regression(y_true, y_pred, metrics=[metric_lower])
        model_scores[name] = m[metric_lower]
        full_metrics[name] = evaluate_regression(y_true, y_pred)

    # Sort comparison table
    sorted_names = sorted(
        names,
        key=lambda n: model_scores[n] if np.isfinite(model_scores[n]) else (
            -float("inf") if lower_is_better else float("inf")
        ),
        reverse=not lower_is_better,
    )

    comparison_table: Dict[str, Dict[str, Any]] = {}
    for name in sorted_names:
        entry: Dict[str, Any] = {}
        for k, v in full_metrics[name].items():
            if isinstance(v, float) and k.endswith("_str"):
                entry[k.replace("_str", "")] = v
            elif isinstance(v, float):
                entry[k] = v
        comparison_table[name] = entry

    # Statistical tests (paired t-test on absolute errors)
    statistical_tests: Dict[str, Dict[str, Any]] = {}
    if test == "ttest":
        errors_dict: Dict[str, np.ndarray] = {}
        for name in names:
            yp = np.asarray(results_dict[name]["y_pred"]).ravel()
            errors_dict[name] = np.abs(
                np.asarray(y_true).ravel() - yp
            )

        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                e_a = errors_dict[a]
                e_b = errors_dict[b]

                if len(e_a) == len(e_b) and len(e_a) > 1:
                    t_stat, p_val = sp_stats.ttest_rel(e_a, e_b, nan_policy="omit")
                    significant = bool(p_val < 0.05)
                else:
                    t_stat, p_val, significant = float("nan"), float("nan"), False

                pair_key = f"{a} vs {b}"
                statistical_tests[pair_key] = {
                    "t_stat": float(t_stat),
                    "p_value": float(p_val),
                    "significant": significant,
                }

    # Determine best model
    best_model = sorted_names[0]

    return {
        "comparison_table": comparison_table,
        "best_model": best_model,
        "metric": metric_lower,
        "statistical_tests": statistical_tests,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  Formatted reporting
# ═══════════════════════════════════════════════════════════════════════════════


def report_to_string(
    metrics_dict: Dict[str, Any],
    title: str = "Model Evaluation Report",
) -> str:
    """Format an evaluation metrics dict into a human-readable string.

    Parameters
    ----------
    metrics_dict : dict
        Output from ``evaluate()``, ``evaluate_regression()``,
        ``evaluate_classification()``, or ``cross_validate()``.
    title : str, default="Model Evaluation Report"
        Title for the report header.

    Returns
    -------
    report : str
        Formatted string ready for ``print()`` or file writing.
    """
    lines: List[str] = []
    sep = "=" * 60
    lines.append(sep)
    lines.append(f"  {title}")
    lines.append(sep)

    # Check for CV-specific keys
    if "mean_metrics" in metrics_dict:
        lines.append("")
        lines.append("-- Cross-Validation Results --")
        lines.append(f"  Method:    {metrics_dict.get('method', 'N/A')}")
        lines.append(f"  Folds:     {metrics_dict.get('n_folds', 'N/A')}")

        mm = metrics_dict["mean_metrics"]
        sm = metrics_dict["std_metrics"]
        for k in sorted(mm.keys()):
            mv = mm[k]
            sv = sm.get(k, float("nan"))
            if np.isfinite(mv):
                lines.append(f"  {k:>12s}: {mv:.4f} +- {sv:.4f}")
            else:
                lines.append(f"  {k:>12s}: NaN")

        if "all_y_true" in metrics_dict and "all_y_pred" in metrics_dict:
            yt = metrics_dict["all_y_true"]
            yp = metrics_dict["all_y_pred"]
            lines.append("")
            lines.append("-- Overall CV Predictions --")
            lines.append(f"  Samples: {len(yt)}")
            lines.append(f"  R2:      {float(r2_score(yt, yp)):.4f}" if len(yt) > 1 else "  R2: N/A")

        return "\n".join(lines)

    # Flat metrics (from evaluate / evaluate_regression / evaluate_classification)
    float_items = [
        (k, v) for k, v in metrics_dict.items()
        if isinstance(v, float) and not k.endswith("_str")
    ]
    str_items = [
        (k, v) for k, v in metrics_dict.items()
        if isinstance(v, str) and k.endswith("_str")
    ]

    if float_items:
        lines.append("")
        lines.append("-- Metrics --")
        for k, v in sorted(float_items):
            if np.isfinite(v):
                lines.append(f"  {k:>12s}: {v:.4f}")
            else:
                lines.append(f"  {k:>12s}: Inf")

    # Confusion matrix
    if "confusion_matrix" in metrics_dict:
        cm = metrics_dict["confusion_matrix"]
        lines.append("")
        lines.append("-- Confusion Matrix --")
        cm_str = str(cm)
        for line in cm_str.split("\n"):
            lines.append(f"  {line}")

    # Classification report
    if "classification_report" in metrics_dict:
        cr = metrics_dict["classification_report"]
        if cr:
            lines.append("")
            lines.append("-- Classification Report --")
            for line in cr.strip().split("\n"):
                lines.append(f"  {line}")

    lines.append("")
    lines.append(sep)

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# 8.  Options / introspection
# ═══════════════════════════════════════════════════════════════════════════════


def get_evaluation_options(metric_type: str = "all") -> Dict[str, Dict[str, Any]]:
    """Get descriptions of available evaluation metrics.

    Parameters
    ----------
    metric_type : str, default="all"
        One of ``"all"``, ``"regression"``, or ``"classification"``.

    Returns
    -------
    options : dict
        Mapping from metric name to ``{"description": str, "requires": str}``.
    """
    if metric_type == "all":
        result = {}
        result.update(__REGRESSION_METRICS)
        result.update(__CLASSIFICATION_METRICS)
        return result
    elif metric_type == "regression":
        return dict(__REGRESSION_METRICS)
    elif metric_type == "classification":
        return dict(__CLASSIFICATION_METRICS)
    else:
        raise ValueError(
            f"Unknown metric_type '{metric_type}'. "
            f"Use 'all', 'regression', or 'classification'."
        )

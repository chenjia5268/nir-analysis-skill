"""
nir_model_interpret.py — Model interpretability for NIR spectroscopy.

Provides four interpretation methods for understanding which wavelengths
drive model predictions:

1. **SHAP values** (optional dependency)
   — Model-agnostic (KernelExplainer) or tree-specific (TreeExplainer)
   feature attribution via Shapley values.

2. **VIP scores** (NIR-specific, no extra deps)
   — Variable Importance in Projection for PLS models.  Native
   implementation of the Wold et al. algorithm.

3. **Permutation feature importance** (model-agnostic)
   — Wraps sklearn.inspection.permutation_importance.  Works with any
   fitted estimator.

4. **Wavelength contribution analysis** (coefficient-based)
   — Extracts coefficients from linear models (PLSR, PCR, LinearRegression)
   with optional standard-deviation normalisation.

Unified API
-----------
>>> result = interpret(model, X, method="shap")
>>> plot_importance(result, save_path="importance.png")
>>> get_interpret_options()
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "interpret_shap",
    "plot_shap_summary",
    "plot_shap_bar",
    "plot_shap_dependence",
    "compute_vip_scores",
    "plot_vip_scores",
    "get_top_wavelengths",
    "permutation_importance",
    "plot_permutation_importance",
    "coefficient_importance",
    "plot_coefficients",
    "interpret",
    "plot_importance",
    "get_interpret_options",
]

# ── sklearn (always available) ────────────────────────────────────────────────
from sklearn.inspection import permutation_importance as _sk_permutation_importance

# ═══════════════════════════════════════════════════════════════════════════════
# Internal helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _unwrap_model(model):
    """Extract the underlying sklearn estimator from a wrapper, if present.

    Handles:
    * ``PLSRModel``, ``PCRModel``, ``PLSDAModel``, ``OPLSModel``  (.model_)
    * ``NIRModelWrapper``  (.model_)
    * Raw sklearn estimators — returned unchanged.
    """
    if hasattr(model, "model_") and hasattr(model.model_, "predict"):
        return model.model_
    return model


def _ensure_dir(path: str) -> None:
    """Create parent directory for *path* if it does not exist."""
    parent = os.path.dirname(path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)


def _resolve_feature_names(
    n_features: int,
    feature_names: Optional[Union[List[str], np.ndarray]] = None,
    wavelengths: Optional[np.ndarray] = None,
) -> List[str]:
    """Return a list of *n_features* feature name strings.

    Priority: *wavelengths* → *feature_names* → index strings.
    """
    if wavelengths is not None:
        wl = np.asarray(wavelengths).ravel()
        if len(wl) == n_features:
            return [f"{v:.1f}" for v in wl]
    if feature_names is not None:
        fn = list(feature_names)
        if len(fn) == n_features:
            return fn
    return [str(i) for i in range(n_features)]


def _save_and_close(save_path: Optional[str], dpi: int = 150) -> Optional[str]:
    """Save the current matplotlib figure and close it.

    Parameters
    ----------
    save_path : str or None
        If provided, save the figure to this path.
    dpi : int
        Dots per inch for the saved figure.

    Returns
    -------
    save_path or None
    """
    if save_path is not None:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    return save_path


# ═══════════════════════════════════════════════════════════════════════════════
# 1. SHAP-based interpretation (optional dependency)
# ═══════════════════════════════════════════════════════════════════════════════

_SHAP_AVAILABLE: Optional[bool] = None


def _check_shap() -> None:
    """Lazy-import SHAP; raises ImportError if not installed."""
    global _SHAP_AVAILABLE
    if _SHAP_AVAILABLE is False:
        raise ImportError(
            "SHAP is not installed. Install with:  pip install shap"
        )
    if _SHAP_AVAILABLE is None:
        try:
            import shap  # noqa: F401

            _SHAP_AVAILABLE = True
        except ImportError:
            _SHAP_AVAILABLE = False
            raise ImportError(
                "SHAP is not installed. Install with:  pip install shap"
            )


def interpret_shap(
    model,
    X: np.ndarray,
    feature_names: Optional[Union[List[str], np.ndarray]] = None,
    method: str = "auto",
    **kwargs,
) -> Dict[str, Any]:
    """Compute SHAP (SHapley Additive exPlanations) values.

    Parameters
    ----------
    model : estimator or wrapper
        A fitted model.  Wrapped models (``PLSRModel``, ``NIRModelWrapper``)
        are automatically unwrapped.
    X : ndarray, shape ``(n_samples, n_features)``
        Background / explanation data.
    feature_names : list or ndarray, optional
        Names for each feature (wavelength).
    method : str, default ``"auto"``
        SHAP explainer type:

        * ``"auto"`` — use ``TreeExplainer`` for tree-based models
          (RandomForest, XGBoost, LightGBM, etc.), ``KernelExplainer``
          otherwise.
        * ``"tree"`` — ``shap.TreeExplainer``
        * ``"kernel"`` — ``shap.KernelExplainer`` (model-agnostic, slow for
          high-dimensional data; consider background subsampling).
        * ``"linear"`` — ``shap.LinearExplainer`` (for linear models).
    **kwargs
        Passed to the SHAP explainer constructor.

    Returns
    -------
    result : dict
        - ``shap_values`` : ndarray — SHAP values of shape
          ``(n_samples, n_features)`` or ``(n_samples, n_features, n_classes)``.
        - ``expected_value`` : float or ndarray — base value.
        - ``feature_names`` : list of str.
        - ``method`` : str — the method used.

    Raises
    ------
    ImportError
        If ``shap`` is not installed.
    """
    _check_shap()
    import shap

    model_inner = _unwrap_model(model)
    X = np.asarray(X, dtype=float)

    # Determine explainer
    if method == "auto":
        try:
            explainer = shap.TreeExplainer(model_inner, **kwargs)
            method = "tree"
        except Exception:
            # Fall back to KernelExplainer
            explainer = shap.KernelExplainer(model_inner.predict, X, **kwargs)
            method = "kernel"
    elif method == "tree":
        explainer = shap.TreeExplainer(model_inner, **kwargs)
    elif method == "kernel":
        explainer = shap.KernelExplainer(model_inner.predict, X, **kwargs)
    elif method == "linear":
        explainer = shap.LinearExplainer(model_inner, X, **kwargs)
    else:
        raise ValueError(
            f"Unknown SHAP method: {method!r}. "
            f"Available: 'auto', 'tree', 'kernel', 'linear'"
        )

    shap_values = explainer.shap_values(X)
    expected_value = explainer.expected_value

    n_features = X.shape[1]
    names = _resolve_feature_names(n_features, feature_names=feature_names)

    return {
        "shap_values": shap_values,
        "expected_value": expected_value,
        "feature_names": names,
        "method": f"shap_{method}",
    }


def plot_shap_summary(
    shap_values: np.ndarray,
    X: np.ndarray,
    feature_names: Optional[Union[List[str], np.ndarray]] = None,
    max_display: int = 20,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """SHAP beeswarm / summary plot.

    Parameters
    ----------
    shap_values : ndarray
        SHAP values from :func:`interpret_shap`.
    X : ndarray
        Feature matrix used to compute SHAP values.
    feature_names : list or ndarray, optional
    max_display : int, default 20
        Maximum number of features to show.
    save_path : str, optional
        Path to save the figure.

    Returns
    -------
    save_path or None
    """
    _check_shap()
    import shap

    n_features = X.shape[1]
    names = _resolve_feature_names(n_features, feature_names=feature_names)

    shap.summary_plot(
        shap_values,
        X,
        feature_names=names,
        max_display=max_display,
        show=False,
    )
    return _save_and_close(save_path)


def plot_shap_bar(
    shap_values: np.ndarray,
    X: np.ndarray,
    feature_names: Optional[Union[List[str], np.ndarray]] = None,
    max_display: int = 20,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """SHAP bar plot — mean absolute SHAP value per feature.

    Parameters
    ----------
    shap_values : ndarray
    X : ndarray
    feature_names : list or ndarray, optional
    max_display : int, default 20
    save_path : str, optional

    Returns
    -------
    save_path or None
    """
    _check_shap()
    import shap

    n_features = X.shape[1]
    names = _resolve_feature_names(n_features, feature_names=feature_names)

    shap.bar_plot(
        shap_values,
        X,
        feature_names=names,
        max_display=max_display,
        show=False,
    )
    return _save_and_close(save_path)


def plot_shap_dependence(
    shap_values: np.ndarray,
    X: np.ndarray,
    feature_index: int = 0,
    feature_names: Optional[Union[List[str], np.ndarray]] = None,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """SHAP dependence plot for a specific feature (wavelength).

    Parameters
    ----------
    shap_values : ndarray
    X : ndarray
    feature_index : int, default 0
        Index of the feature to plot.
    feature_names : list or ndarray, optional
    save_path : str, optional

    Returns
    -------
    save_path or None
    """
    _check_shap()
    import shap

    n_features = X.shape[1]
    names = _resolve_feature_names(n_features, feature_names=feature_names)

    shap.dependence_plot(
        feature_index,
        shap_values,
        X,
        feature_names=names,
        show=False,
    )
    return _save_and_close(save_path)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. VIP scores (NIR-specific, native implementation)
# ═══════════════════════════════════════════════════════════════════════════════


def compute_vip_scores(
    pls_model,
    X: Optional[np.ndarray] = None,
    y: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute Variable Importance in Projection (VIP) scores.

    Implements the standard VIP formula from Wold et al.::

        VIP_j = √(p · Σₐ (w_aj² × SS_a) / Σₐ SS_a)

    where:

    * *p* = number of features (wavelengths)
    * *w_aj* = weight of feature *j* in PLS component *a*
    * *SS_a* = sum of squares explained by component *a*

    Features with VIP > 1.0 are conventionally considered important.

    Parameters
    ----------
    pls_model : PLS estimator or wrapper
        A fitted PLS model (``PLSRegression``, ``PLSRModel``, or any wrapper
        containing one).  Must have ``.x_weights_`` and ``.y_scores_``
        attributes.
    X : ndarray, optional
        Not required for sklearn PLS models (all info is in the fitted
        estimator).  Provided for API consistency.
    y : ndarray, optional
        Not required for sklearn PLS models.

    Returns
    -------
    vip_scores : ndarray, shape ``(n_features,)``
        VIP score for each wavelength.

    Raises
    ------
    TypeError
        If the model does not have the required PLS attributes.
    """
    model = _unwrap_model(pls_model)

    if not hasattr(model, "x_weights_"):
        raise TypeError(
            "Model must have 'x_weights_' attribute (requires a fitted PLS "
            f"model). Got {type(model).__name__}."
        )

    W = model.x_weights_  # (n_features, n_components)
    if W.ndim == 1:
        W = W.reshape(-1, 1)

    # Explained sum of squares per component
    if hasattr(model, "y_scores_"):
        scores = model.y_scores_  # (n_samples, n_components)
    elif hasattr(model, "x_scores_"):
        scores = model.x_scores_
    else:
        raise TypeError("Model has neither 'y_scores_' nor 'x_scores_'.")

    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)

    SS = np.sum(scores ** 2, axis=0)  # (n_components,)
    total_SS = np.sum(SS)

    if total_SS == 0:
        return np.zeros(W.shape[0])

    p = W.shape[0]  # number of features
    W_sq = W ** 2
    weighted_sum = W_sq @ SS  # (n_features,)

    vip = np.sqrt(p * weighted_sum / total_SS)
    return vip


def plot_vip_scores(
    vip_scores: np.ndarray,
    wavelengths: Optional[np.ndarray] = None,
    threshold: float = 1.0,
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (12, 5),
    xunit: str = "auto",
) -> Optional[str]:
    """Bar / line plot of VIP scores with threshold line.

    Bars above the VIP threshold are highlighted in a different colour.

    Parameters
    ----------
    vip_scores : ndarray, shape ``(n_features,)``
        VIP scores from :func:`compute_vip_scores`.
    wavelengths : ndarray, optional
        Wavelength values for the x-axis.
    threshold : float, default 1.0
        VIP threshold line (convention: VIP > 1 is important).
    save_path : str, optional
        Path to save the figure.
    figsize : tuple, default (12, 5)
        Figure dimensions.

    Returns
    -------
    save_path or None
    """
    n_features = len(vip_scores)
    x = (
        np.asarray(wavelengths).ravel()
        if wavelengths is not None
        else np.arange(n_features)
    )

    fig, ax = plt.subplots(figsize=figsize)
    colors = [
        "#d62728" if v > threshold else "#7f7f7f" for v in vip_scores
    ]
    ax.bar(x, vip_scores, color=colors, width=0.8 * (x[-1] - x[0]) / n_features if n_features > 1 else 0.8)
    ax.axhline(y=threshold, color="#1f77b4", linestyle="--", linewidth=1.5,
               label=f"VIP = {threshold}")
    if wavelengths is None:
        xlabel = "Feature index"
    else:
        is_wavenumber = xunit == "wavenumber" or (
            xunit == "auto"
            and (x[0] > x[-1] or (3500 <= np.min(x) and np.max(x) <= 13000))
        )
        xlabel = "Wavenumber (cm$^{-1}$)" if is_wavenumber else "Wavelength (nm)"
    ax.set_xlabel(xlabel)
    ax.set_ylabel("VIP Score")
    ax.set_title("Variable Importance in Projection (VIP)")
    ax.legend()

    return _save_and_close(save_path)


def get_top_wavelengths(
    vip_scores: np.ndarray,
    wavelengths: np.ndarray,
    n_top: int = 10,
) -> List[Tuple[float, float]]:
    """Return the top *n_top* wavelengths ranked by VIP score.

    Parameters
    ----------
    vip_scores : ndarray, shape ``(n_features,)``
    wavelengths : ndarray, shape ``(n_features,)``
    n_top : int, default 10

    Returns
    -------
    list of (wavelength, score) tuples
        Sorted by VIP score descending.
    """
    vip = np.asarray(vip_scores).ravel()
    wl = np.asarray(wavelengths).ravel()
    order = np.argsort(vip)[::-1]
    return [(float(wl[i]), float(vip[i])) for i in order[:n_top]]


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Permutation feature importance (model-agnostic)
# ═══════════════════════════════════════════════════════════════════════════════


def permutation_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 10,
    metric: str = "r2",
    random_state: int = 42,
    **kwargs,
) -> Dict[str, Any]:
    """Compute permutation feature importance.

    Wraps ``sklearn.inspection.permutation_importance``.  Perturbs each
    feature at a time and measures the drop in predictive performance.

    Parameters
    ----------
    model : estimator or wrapper
        A fitted model.  Wrappers are automatically unwrapped.
    X : ndarray, shape ``(n_samples, n_features)``
    y : ndarray, shape ``(n_samples,)``
    n_repeats : int, default 10
        Number of shuffles per feature.
    metric : str, default ``"r2"``
        Scorer string (sklearn-compatible, e.g. ``"r2"``,
        ``"neg_mean_squared_error"``, ``"accuracy"``).
    random_state : int, default 42
    **kwargs
        Additional arguments passed to
        ``sklearn.inspection.permutation_importance``.

    Returns
    -------
    result : dict
        - ``importances_mean`` : ndarray, shape ``(n_features,)`` —
          mean importance across repeats.
        - ``importances_std`` : ndarray, shape ``(n_features,)`` —
          standard deviation across repeats.
        - ``importances`` : ndarray, shape ``(n_features, n_repeats)`` —
          raw importance scores.
        - ``metric`` : str — the scorer used.
    """
    model_inner = _unwrap_model(model)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()

    result = _sk_permutation_importance(
        model_inner,
        X,
        y,
        n_repeats=n_repeats,
        scoring=metric,
        random_state=random_state,
        **kwargs,
    )

    return {
        "importances_mean": result.importances_mean,
        "importances_std": result.importances_std,
        "importances": result.importances,
        "metric": metric,
    }


def plot_permutation_importance(
    importances: Dict[str, Any],
    feature_names: Optional[Union[List[str], np.ndarray]] = None,
    n_top: int = 20,
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 6),
) -> Optional[str]:
    """Bar plot of permutation importance with error bars.

    Parameters
    ----------
    importances : dict
        Result from :func:`permutation_importance`.
    feature_names : list or ndarray, optional
    n_top : int, default 20
        Number of top features to display.
    save_path : str, optional
    figsize : tuple, default (10, 6)

    Returns
    -------
    save_path or None
    """
    mean_imp = importances["importances_mean"]
    std_imp = importances["importances_std"]
    n_features = len(mean_imp)

    n_top = min(n_top, n_features)

    # Sort by absolute importance
    order = np.argsort(np.abs(mean_imp))[::-1][:n_top]

    names = _resolve_feature_names(n_features, feature_names=feature_names)
    top_names = [names[i] for i in order]
    top_means = mean_imp[order]
    top_stds = std_imp[order]

    fig, ax = plt.subplots(figsize=figsize)
    y_pos = np.arange(n_top)
    ax.barh(y_pos, top_means, xerr=top_stds, color="#1f77b4", ec="k",
            capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names)
    ax.set_xlabel("Permutation importance (decrease in score)")
    ax.set_title(f"Permutation Feature Importance (top {n_top})")
    ax.axvline(x=0, color="gray", linestyle="-", linewidth=0.5)
    ax.invert_yaxis()
    fig.tight_layout()

    return _save_and_close(save_path)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Wavelength contribution analysis (coefficients)
# ═══════════════════════════════════════════════════════════════════════════════


def coefficient_importance(
    model,
    X: Optional[np.ndarray] = None,
    feature_names: Optional[Union[List[str], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Extract and rank regression coefficients from a linear model.

    Works with:
    * ``PLSRegression`` (via ``.coef_``)
    * ``LinearRegression``
    * ``PLSRModel``, ``PCRModel``, ``NIRModelWrapper`` (auto-unwrapped)

    Parameters
    ----------
    model : estimator or wrapper
        A fitted linear model with a ``.coef_`` attribute.
    X : ndarray, optional
        Spectral data used for fitting.  If provided, coefficients are
        normalised by ``std(X, axis=0)`` for fair comparison across
        wavelengths with different scales.
    feature_names : list or ndarray, optional

    Returns
    -------
    result : dict
        - ``coefficients`` : ndarray, shape ``(n_features,)`` — raw
          (or normalised) coefficients.
        - ``abs_coefficients`` : ndarray — absolute values.
        - ``top_features`` : list of (index, coefficient) tuples — top 10
          by absolute value, sorted descending.
        - ``feature_names`` : list of str.
    """
    model_inner = _unwrap_model(model)

    if not hasattr(model_inner, "coef_"):
        raise TypeError(
            f"Model does not have a 'coef_' attribute "
            f"({type(model_inner).__name__})."
        )

    coef = np.asarray(model_inner.coef_)

    # Flatten: (n_targets, n_features) → (n_features,)
    if coef.ndim == 2:
        if coef.shape[0] == 1:
            coef = coef.ravel()
        else:
            # Multi-target: take norm across targets
            coef = np.linalg.norm(coef, axis=0)

    coef = coef.ravel()
    n_features = len(coef)

    # Optional normalisation by std(X) for fair comparison
    if X is not None:
        X_arr = np.asarray(X, dtype=float)
        x_std = np.std(X_arr, axis=0)
        x_std[x_std == 0] = 1.0
        coef = coef * x_std

    abs_coef = np.abs(coef)
    order = np.argsort(abs_coef)[::-1]
    top_n = min(10, n_features)
    top_features = [
        (int(order[i]), float(coef[order[i]])) for i in range(top_n)
    ]

    names = _resolve_feature_names(n_features, feature_names=feature_names)

    return {
        "coefficients": coef,
        "abs_coefficients": abs_coef,
        "top_features": top_features,
        "feature_names": names,
    }


def plot_coefficients(
    coeff_result: Dict[str, Any],
    wavelengths: Optional[np.ndarray] = None,
    n_top: int = 15,
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 6),
    xunit: str = "auto",
) -> Optional[str]:
    """Bar plot of largest positive and negative coefficients.

    Parameters
    ----------
    coeff_result : dict
        Result from :func:`coefficient_importance`.
    wavelengths : ndarray, optional
        Wavelength values for x-axis labels.
    n_top : int, default 15
        Number of top features to display (will show both positive and
        negative tails if available).
    save_path : str, optional
    figsize : tuple, default (10, 6)

    Returns
    -------
    save_path or None
    """
    coef = coeff_result["coefficients"]
    n_features = len(coef)

    # Separate positive and negative
    pos_idx = np.where(coef > 0)[0]
    neg_idx = np.where(coef < 0)[0]

    # Sort each by absolute magnitude
    pos_order = pos_idx[np.argsort(coef[pos_idx])[::-1]]
    neg_order = neg_idx[np.argsort(np.abs(coef[neg_idx]))[::-1]]

    # Take top from each tail
    half = max(1, n_top // 2)
    top_pos = pos_order[:half]
    top_neg = neg_order[:half]

    # Combine, keeping the overall top n_top
    combined = np.concatenate([top_pos, top_neg])
    combined = combined[
        np.argsort(np.abs(coef[combined]))[::-1][:n_top]
    ]

    if wavelengths is not None:
        wl = np.asarray(wavelengths).ravel()
        x_labels = [f"{wl[i]:.1f}" for i in combined]
    else:
        x_labels = [str(i) for i in combined]

    values = coef[combined]
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in values]

    fig, ax = plt.subplots(figsize=figsize)
    y_pos = np.arange(len(combined))
    ax.barh(y_pos, values, color=colors, ec="k")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(x_labels)
    ax.set_xlabel("Coefficient value")
    if wavelengths is None:
        variable_name = "Feature"
    else:
        is_wavenumber = xunit == "wavenumber" or (
            xunit == "auto"
            and (wl[0] > wl[-1] or (3500 <= np.min(wl) and np.max(wl) <= 13000))
        )
        variable_name = "Wavenumber" if is_wavenumber else "Wavelength"
    ax.set_title(f"Top {len(combined)} {variable_name} Contributions")
    ax.axvline(x=0, color="gray", linestyle="-", linewidth=0.5)
    ax.invert_yaxis()

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#d62728", label="Positive"),
        Patch(facecolor="#1f77b4", label="Negative"),
    ]
    ax.legend(handles=legend_elements)

    fig.tight_layout()
    return _save_and_close(save_path)


# ═══════════════════════════════════════════════════════════════════════════════
# Unified API
# ═══════════════════════════════════════════════════════════════════════════════

_INTERPRET_METHODS: Dict[str, Dict[str, Any]] = {
    "shap": {
        "description": (
            "SHAP values — Shapley-based feature attribution. "
            "Optional: requires 'pip install shap'. "
            "Supports tree, kernel, and linear explainers."
        ),
        "requires_y": False,
        "optional_dep": True,
    },
    "vip": {
        "description": (
            "VIP scores — Variable Importance in Projection for PLS "
            "models. Native implementation (no extra deps). "
            "Features with VIP > 1 are conventionally considered important."
        ),
        "requires_y": False,
        "optional_dep": False,
    },
    "permutation": {
        "description": (
            "Permutation feature importance — model-agnostic. "
            "Shuffles each feature and measures performance drop. "
            "Requires y (ground truth)."
        ),
        "requires_y": True,
        "optional_dep": False,
    },
    "coefficient": {
        "description": (
            "Coefficient importance — extracts regression coefficients "
            "from linear models (PLSR, PCR, LinearRegression). "
            "Normalised by feature std if X is provided."
        ),
        "requires_y": False,
        "optional_dep": False,
    },
}


def get_interpret_options() -> Dict[str, Dict[str, Any]]:
    """Return descriptions of all available interpretation methods.

    Returns
    -------
    dict
        ``{method_name: {"description": str, "requires_y": bool, ...}}``
        — 4 entries.
    """
    result = {}
    for k, v in _INTERPRET_METHODS.items():
        result[k] = dict(v)
    return result


def interpret(
    model,
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    method: str = "shap",
    feature_names: Optional[Union[List[str], np.ndarray]] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Unified interpretation dispatcher.

    Parameters
    ----------
    model : estimator or wrapper
        A fitted model.
    X : ndarray, shape ``(n_samples, n_features)``
        Spectral data (used as background for SHAP, or for normalisation).
    y : ndarray, optional
        Target values.  Required for ``"permutation"``.
    method : str, default ``"shap"``
        Interpretation method.  One of the keys from
        :func:`get_interpret_options`.
    feature_names : list or ndarray, optional
    **kwargs
        Additional arguments passed to the specific interpretation
        function.

    Returns
    -------
    result : dict
        Interpretation results.  Always includes ``"method"``.
        See specific functions for details.

    Raises
    ------
    ValueError
        If *method* is unknown or *y* is missing when required.
    """
    method = method.lower()
    if method not in _INTERPRET_METHODS:
        raise ValueError(
            f"Unknown interpretation method: {method!r}. "
            f"Available: {', '.join(sorted(_INTERPRET_METHODS))}"
        )

    if _INTERPRET_METHODS[method]["requires_y"] and y is None:
        raise ValueError(
            f"Method {method!r} requires y (target values)."
        )

    if method == "shap":
        return interpret_shap(model, X, feature_names=feature_names, **kwargs)

    elif method == "vip":
        vip = compute_vip_scores(model, X=X, y=y)
        n_features = X.shape[1]
        names = _resolve_feature_names(n_features, feature_names=feature_names)
        return {
            "method": "vip",
            "vip_scores": vip,
            "feature_names": names,
        }

    elif method == "permutation":
        if y is None:
            raise ValueError("y is required for permutation importance.")
        pi_result = permutation_importance(
            model, X, y, **kwargs
        )
        n_features = X.shape[1]
        names = _resolve_feature_names(n_features, feature_names=feature_names)
        pi_result["method"] = "permutation"
        pi_result["feature_names"] = names
        return pi_result

    elif method == "coefficient":
        coef_result = coefficient_importance(
            model, X=X, feature_names=feature_names
        )
        coef_result["method"] = "coefficient"
        return coef_result

    # Should not reach here
    raise ValueError(f"Unknown method: {method}")


def plot_importance(
    importance_data: Dict[str, Any],
    method: str = "bar",
    wavelengths: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
    **kwargs,
) -> Optional[str]:
    """Generic plotting dispatcher for interpretation results.

    Parameters
    ----------
    importance_data : dict
        Result from :func:`interpret` or any individual interpretation
        function.
    method : str, default ``"bar"``
        Plot type.  Currently supported:

        * ``"bar"`` — automatic dispatch based on ``importance_data`` method.
    wavelengths : ndarray, optional
    save_path : str, optional
    **kwargs
        Passed to the specific plotting function.

    Returns
    -------
    save_path or None
    """
    # Determine the interpretation method from the data dict
    data_method = importance_data.get("method", "coefficient")

    if data_method == "shap" or "shap_values" in importance_data:
        # SHAP: default to summary plot
        if "shap_values" in importance_data:
            return plot_shap_summary(
                importance_data["shap_values"],
                np.atleast_2d(
                    np.zeros((1, len(importance_data.get("feature_names", []))))
                ),
                feature_names=importance_data.get("feature_names"),
                save_path=save_path,
                **kwargs,
            )

    elif data_method == "vip" or "vip_scores" in importance_data:
        return plot_vip_scores(
            importance_data["vip_scores"],
            wavelengths=wavelengths,
            save_path=save_path,
            **kwargs,
        )

    elif data_method == "permutation" or "importances_mean" in importance_data:
        return plot_permutation_importance(
            importance_data,
            feature_names=importance_data.get("feature_names"),
            save_path=save_path,
            **kwargs,
        )

    elif data_method == "coefficient" or "coefficients" in importance_data:
        return plot_coefficients(
            importance_data,
            wavelengths=wavelengths,
            save_path=save_path,
            **kwargs,
        )

    raise ValueError(
        f"Cannot determine plot type from data with method={data_method!r}."
    )

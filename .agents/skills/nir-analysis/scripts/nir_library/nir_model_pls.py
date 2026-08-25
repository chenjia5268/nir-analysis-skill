"""
nir_model_pls.py — PLS family models for NIR spectroscopy.

Provides four model types built on sklearn:
  - PLSR:  Partial Least Squares Regression (regression)
  - PLS-DA: PLS Discriminant Analysis (classification)
  - PCR:   Principal Component Regression (PCA + linear regression)
  - OPLS:  Orthogonal PLS (simplified: PLS with orthogonal component removal)

All models expose a consistent API:
    .model_      — underlying sklearn estimator
    .predict(X)  — prediction method
    .n_components_ — effective number of components used
"""

from __future__ import annotations

import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelBinarizer, LabelEncoder

# ═══════════════════════════════════════════════════════════════════════════════
# Utility: model protocol / base class pattern
# ═══════════════════════════════════════════════════════════════════════════════


class _NIRPLSModel:
    """Shared mixin for NIR PLS family models.

    Provides common attributes used across all model types.
    """

    def __init__(self):
        self.model_: Any = None
        self.n_components_: int = 0
        self._fitted: bool = False

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                f"{type(self).__name__} has not been fitted yet. "
                "Call .fit(X, y) first."
            )

    def _validate_input(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> None:
        if not isinstance(X, np.ndarray):
            X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        if y is not None:
            y = np.asarray(y)
            if y.ndim == 1:
                y = y.ravel()
            if len(X) != len(y):
                raise ValueError(
                    f"X and y must have same number of samples: "
                    f"{len(X)} vs {len(y)}"
                )
        return X, y


# ═══════════════════════════════════════════════════════════════════════════════
# PLSR — Partial Least Squares Regression
# ═══════════════════════════════════════════════════════════════════════════════


class PLSRModel(_NIRPLSModel, RegressorMixin):
    """Partial Least Squares Regression (PLSR) model.

    Wraps ``sklearn.cross_decomposition.PLSRegression`` with cross-validation
    based n_components selection.

    Parameters
    ----------
    n_components : int, default=10
        Number of PLS components to use.
        If ``"auto"``, the optimal number is determined by CV.
    scale : bool, default=True
        Whether to scale X before fitting (standardise).
    max_components : int, default=20
        Maximum components to consider when n_components="auto".
    cv : int, default=5
        Number of CV folds when n_components="auto".
    **kwargs : dict
        Additional keyword arguments passed to PLSRegression.
    """

    def __init__(
        self,
        n_components: Union[int, str] = 10,
        scale: bool = True,
        max_components: int = 20,
        cv: int = 5,
        **kwargs,
    ):
        super().__init__()
        self.n_components = n_components
        self.scale = scale
        self.max_components = max_components
        self.cv = cv
        self.kwargs = kwargs
        self._scaler: Optional[StandardScaler] = None
        self._x_mean: Optional[np.ndarray] = None
        self._x_std: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLSRModel":
        """Fit PLSR model.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Spectral data.
        y : ndarray of shape (n_samples,)
            Target values.

        Returns
        -------
        self : PLSRModel
            Fitted model.
        """
        X, y = self._validate_input(X, y)

        # Determine optimal n_components if "auto"
        if isinstance(self.n_components, str) and self.n_components == "auto":
            n_components = optimize_n_components(
                X,
                y,
                max_components=self.max_components,
                cv=self.cv,
                model_type="plsr",
                scale=self.scale,
            )
        else:
            n_components = int(self.n_components)

        n_components = min(n_components, X.shape[1], X.shape[0] - 1)
        n_components = max(1, n_components)
        self.n_components_ = n_components

        # Optionally scale
        if self.scale:
            self._scaler = StandardScaler()
            X_scaled = self._scaler.fit_transform(X)
        else:
            X_scaled = X.copy()

        y = y.ravel()

        pls_kwargs = dict(self.kwargs)
        pls_kwargs.pop("scale", None)
        self.model_ = PLSRegression(
            n_components=n_components, scale=False, **pls_kwargs
        )
        self.model_.fit(X_scaled, y)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using fitted PLSR model.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Spectral data.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted target values.
        """
        self._check_fitted()
        X, _ = self._validate_input(X)

        if self.scale and self._scaler is not None:
            X_scaled = self._scaler.transform(X)
        else:
            X_scaled = X.copy()

        preds = self.model_.predict(X_scaled)
        return preds.ravel()

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return R² score.

        Parameters
        ----------
        X : ndarray
            Test data.
        y : ndarray
            True target values.

        Returns
        -------
        r2 : float
            Coefficient of determination.
        """
        y_pred = self.predict(X)
        return float(r2_score(y, y_pred))


# ═══════════════════════════════════════════════════════════════════════════════
# PLS-DA — PLS Discriminant Analysis
# ═══════════════════════════════════════════════════════════════════════════════


class PLSDAModel(_NIRPLSModel, ClassifierMixin):
    """PLS Discriminant Analysis (PLS-DA) classifier.

    Converts class labels to dummy variables, fits PLSR, and assigns
    classes via threshold (>0.5 for binary, argmax for multi-class).

    Parameters
    ----------
    n_components : int, default=10
        Number of PLS components.
    scale : bool, default=True
        Whether to scale X before fitting.
    threshold : float, default=0.5
        Decision threshold for binary classification.
    **kwargs : dict
        Additional arguments passed to PLSRegression.
    """

    def __init__(
        self,
        n_components: int = 10,
        scale: bool = True,
        threshold: float = 0.5,
        **kwargs,
    ):
        super().__init__()
        self.n_components = n_components
        self.scale = scale
        self.threshold = threshold
        self.kwargs = kwargs
        self._scaler: Optional[StandardScaler] = None
        self._x_mean: Optional[np.ndarray] = None
        self._x_std: Optional[np.ndarray] = None
        self._label_encoder: Optional[LabelEncoder] = None
        self._label_binarizer: Optional[LabelBinarizer] = None
        self._classes_: Optional[np.ndarray] = None
        self._n_classes: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLSDAModel":
        """Fit PLS-DA classifier.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Spectral data.
        y : ndarray of shape (n_samples,)
            Class labels. Can be string or integer.

        Returns
        -------
        self : PLSDAModel
            Fitted classifier.
        """
        X, y = self._validate_input(X, y)
        y = y.ravel()

        # Encode labels
        self._label_encoder = LabelEncoder()
        y_int = self._label_encoder.fit_transform(y)
        self._classes_ = self._label_encoder.classes_
        self._n_classes = len(self._classes_)

        # Binarize for PLSR
        self._label_binarizer = LabelBinarizer()
        y_dummy = self._label_binarizer.fit_transform(y_int)
        # LabelBinarizer returns (n_samples,) for binary, (n_samples, n_classes) for multi
        if y_dummy.ndim == 1:
            y_dummy = y_dummy.reshape(-1, 1)

        n_components = min(self.n_components, X.shape[1], X.shape[0] - 1)
        n_components = max(1, n_components)
        self.n_components_ = n_components

        # Scale
        if self.scale:
            self._scaler = StandardScaler()
            X_scaled = self._scaler.fit_transform(X)
        else:
            X_scaled = X.copy()

        pls_kwargs = dict(self.kwargs)
        pls_kwargs.pop("scale", None)
        self.model_ = PLSRegression(
            n_components=n_components, scale=False, **pls_kwargs
        )
        self.model_.fit(X_scaled, y_dummy)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Spectral data.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels.
        """
        self._check_fitted()
        X, _ = self._validate_input(X)

        if self.scale and self._scaler is not None:
            X_scaled = self._scaler.transform(X)
        else:
            X_scaled = X.copy()

        y_scores = self.model_.predict(X_scaled)

        if self._n_classes == 2:
            # Binary: threshold
            if y_scores.ndim == 2 and y_scores.shape[1] == 1:
                y_scores = y_scores.ravel()
            y_int = (y_scores > self.threshold).astype(int)
        else:
            # Multi-class: argmax
            if y_scores.ndim == 1:
                y_scores = y_scores.reshape(-1, 1)
            y_int = np.argmax(y_scores, axis=1)

        return self._label_encoder.inverse_transform(y_int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities (for binary classification).

        For multi-class, returns normalised PLS scores.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Spectral data.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Predicted class probabilities.
        """
        self._check_fitted()
        X, _ = self._validate_input(X)

        if self.scale and self._scaler is not None:
            X_scaled = self._scaler.transform(X)
        else:
            X_scaled = (X - self._x_mean) / self._x_std

        y_scores = self.model_.predict(X_scaled)

        if self._n_classes == 2:
            if y_scores.ndim == 2 and y_scores.shape[1] == 1:
                y_scores = y_scores.ravel()
            proba = np.column_stack([1 - y_scores, y_scores])
            proba = np.clip(proba, 0, 1)
            # Re-normalise
            proba = proba / proba.sum(axis=1, keepdims=True)
        else:
            # Normalise scores to probabilities
            scores = y_scores - y_scores.min(axis=1, keepdims=True)
            proba = scores / scores.sum(axis=1, keepdims=True)

        return proba

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return classification accuracy.

        Parameters
        ----------
        X : ndarray
            Test data.
        y : ndarray
            True class labels.

        Returns
        -------
        acc : float
            Accuracy score.
        """
        y_pred = self.predict(X)
        return float(accuracy_score(y, y_pred))


# ═══════════════════════════════════════════════════════════════════════════════
# PCR — Principal Component Regression
# ═══════════════════════════════════════════════════════════════════════════════


class PCRModel(_NIRPLSModel, RegressorMixin):
    """Principal Component Regression (PCR).

    Applies PCA to reduce dimensionality, then fits a linear regression
    on the principal components.

    Parameters
    ----------
    n_components : int, default=10
        Number of principal components to retain.
    scale : bool, default=True
        Whether to scale X before PCA.
    whiten : bool, default=False
        Whether to whiten PCA components.
    **kwargs : dict
        Additional arguments passed to PCA.
    """

    def __init__(
        self,
        n_components: int = 10,
        scale: bool = True,
        whiten: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.n_components = n_components
        self.scale = scale
        self.whiten = whiten
        self.kwargs = kwargs
        self._scaler: Optional[StandardScaler] = None
        self._pca: Optional[PCA] = None
        self._regressor: Optional[LinearRegression] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PCRModel":
        """Fit PCR model: PCA transform → linear regression.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Spectral data.
        y : ndarray of shape (n_samples,)
            Target values.

        Returns
        -------
        self : PCRModel
            Fitted model.
        """
        X, y = self._validate_input(X, y)
        y = y.ravel()

        n_components = min(self.n_components, X.shape[1], X.shape[0])
        n_components = max(1, n_components)
        self.n_components_ = n_components

        # Scale
        if self.scale:
            self._scaler = StandardScaler()
            X_scaled = self._scaler.fit_transform(X)
        else:
            X_scaled = X.copy()

        # PCA
        self._pca = PCA(n_components=n_components, whiten=self.whiten, **self.kwargs)
        X_pca = self._pca.fit_transform(X_scaled)

        # Linear regression
        self._regressor = LinearRegression()
        self._regressor.fit(X_pca, y)

        # Wrap as sklearn-style model_ for consistency
        self.model_ = self._regressor
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using fitted PCR model.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Spectral data.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted target values.
        """
        self._check_fitted()
        X, _ = self._validate_input(X)

        if self.scale and self._scaler is not None:
            X_scaled = self._scaler.transform(X)
        else:
            X_scaled = X.copy()

        X_pca = self._pca.transform(X_scaled)
        return self._regressor.predict(X_pca).ravel()

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return R² score.

        Parameters
        ----------
        X : ndarray
            Test data.
        y : ndarray
            True target values.

        Returns
        -------
        r2 : float
            Coefficient of determination.
        """
        y_pred = self.predict(X)
        return float(r2_score(y, y_pred))

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        """Return PCA explained variance ratio."""
        if self._pca is not None:
            return self._pca.explained_variance_ratio_
        raise RuntimeError("Model not fitted yet.")


# ═══════════════════════════════════════════════════════════════════════════════
# OPLS — Orthogonal PLS (simplified)
# ═══════════════════════════════════════════════════════════════════════════════


class OPLSModel(_NIRPLSModel, RegressorMixin):
    """Orthogonal PLS (OPLS) — simplified implementation.

    Removes orthogonal (uncorrelated) variation from X before applying PLS:

    1. Fit a preliminary PLS model with 1 component.
    2. Compute the orthogonal component(s): variation in X not correlated with y.
    3. Remove orthogonal components from X.
    4. Fit the final PLS model on filtered X.

    Parameters
    ----------
    n_components : int, default=10
        Number of final PLS components.
    n_orthogonal : int, default=1
        Number of orthogonal components to remove.
    scale : bool, default=True
        Whether to scale X before fitting.
    **kwargs : dict
        Additional arguments passed to PLSRegression.
    """

    def __init__(
        self,
        n_components: int = 10,
        n_orthogonal: int = 1,
        scale: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.n_components = n_components
        self.n_orthogonal = n_orthogonal
        self.scale = scale
        self.kwargs = kwargs
        self._scaler: Optional[StandardScaler] = None
        self._x_mean: Optional[np.ndarray] = None
        self._x_std: Optional[np.ndarray] = None
        self._orthogonal_components_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OPLSModel":
        """Fit OPLS model.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Spectral data.
        y : ndarray of shape (n_samples,)
            Target values.

        Returns
        -------
        self : OPLSModel
            Fitted model.
        """
        X, y = self._validate_input(X, y)

        # Scale
        if self.scale:
            self._scaler = StandardScaler()
            X_scaled = self._scaler.fit_transform(X)
        else:
            X_scaled = X.copy()

        y = y.ravel()

        # Step 1: Fit preliminary PLS (1 component) to get weights
        pls_init = PLSRegression(n_components=1, scale=False)
        pls_init.fit(X_scaled, y)
        w = pls_init.x_weights_  # (n_features, 1)

        # Step 2: Compute orthogonal components and remove
        X_orthogonal = X_scaled.copy()
        orthogonal_comps = []

        for _ in range(self.n_orthogonal):
            # PLS scores
            t = X_orthogonal @ w  # (n_samples, 1)

            # Orthogonal component: residual of X after removing predictive part
            # p = X' t / (t' t)  — loadings
            p = (X_orthogonal.T @ t) / (t.T @ t + 1e-12)  # (n_features, 1)
            t_orth = X_orthogonal @ p - t * (p.T @ w) / (w.T @ w + 1e-12)  # orthogonal score
            p_orth = (X_orthogonal.T @ t_orth) / (t_orth.T @ t_orth + 1e-12)  # orthogonal loading

            # Remove orthogonal component
            X_orthogonal = X_orthogonal - t_orth @ p_orth.T
            orthogonal_comps.append(p_orth)

        if orthogonal_comps:
            self._orthogonal_components_ = np.column_stack(orthogonal_comps)

        # Step 3: Fit final PLS on filtered X
        n_final = min(self.n_components, X_orthogonal.shape[1], X_orthogonal.shape[0] - 1)
        n_final = max(1, n_final)
        self.n_components_ = n_final

        pls_kwargs = dict(self.kwargs)
        pls_kwargs.pop("scale", None)
        self.model_ = PLSRegression(
            n_components=n_final, scale=False, **pls_kwargs
        )
        self.model_.fit(X_orthogonal, y)
        self._X_filtered_mean = X_orthogonal.mean(axis=0)
        self._fitted = True
        return self

    def _filter_orthogonal(self, X_scaled: np.ndarray) -> np.ndarray:
        """Remove orthogonal components from scaled X."""
        X_filtered = X_scaled.copy()
        if self._orthogonal_components_ is not None:
            for i in range(self._orthogonal_components_.shape[1]):
                p_orth = self._orthogonal_components_[:, i:i+1]
                # Project and remove
                t_orth = X_filtered @ p_orth
                X_filtered = X_filtered - t_orth @ p_orth.T
        return X_filtered

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using fitted OPLS model.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Spectral data.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted target values.
        """
        self._check_fitted()
        X, _ = self._validate_input(X)

        if self.scale and self._scaler is not None:
            X_scaled = self._scaler.transform(X)
        else:
            X_scaled = X.copy()

        # Remove orthogonal components
        X_filtered = self._filter_orthogonal(X_scaled)

        return self.model_.predict(X_filtered).ravel()

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return R² score.

        Parameters
        ----------
        X : ndarray
            Test data.
        y : ndarray
            True target values.

        Returns
        -------
        r2 : float
            Coefficient of determination.
        """
        y_pred = self.predict(X)
        return float(r2_score(y, y_pred))


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience builder functions
# ═══════════════════════════════════════════════════════════════════════════════


def build_plsr(
    X: np.ndarray, y: np.ndarray, n_components: int = 10, **kwargs
) -> PLSRModel:
    """Build and fit a PLSR model.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Spectral data.
    y : ndarray of shape (n_samples,)
        Target values.
    n_components : int, default=10
        Number of PLS components.
    **kwargs : dict
        Additional arguments passed to PLSRModel.

    Returns
    -------
    model : PLSRModel
        Fitted PLSR model.
    """
    model = PLSRModel(n_components=n_components, **kwargs)
    model.fit(X, y)
    return model


def build_pls_da(
    X: np.ndarray, y: np.ndarray, n_components: int = 10, **kwargs
) -> PLSDAModel:
    """Build and fit a PLS-DA classifier.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Spectral data.
    y : ndarray of shape (n_samples,)
        Class labels.
    n_components : int, default=10
        Number of PLS components.
    **kwargs : dict
        Additional arguments passed to PLSDAModel.

    Returns
    -------
    model : PLSDAModel
        Fitted PLS-DA classifier.
    """
    model = PLSDAModel(n_components=n_components, **kwargs)
    model.fit(X, y)
    return model


def build_pcr(
    X: np.ndarray, y: np.ndarray, n_components: int = 10, **kwargs
) -> PCRModel:
    """Build and fit a PCR model.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Spectral data.
    y : ndarray of shape (n_samples,)
        Target values.
    n_components : int, default=10
        Number of principal components.
    **kwargs : dict
        Additional arguments passed to PCRModel.

    Returns
    -------
    model : PCRModel
        Fitted PCR model.
    """
    model = PCRModel(n_components=n_components, **kwargs)
    model.fit(X, y)
    return model


def build_opls(
    X: np.ndarray, y: np.ndarray, n_components: int = 10, **kwargs
) -> OPLSModel:
    """Build and fit an OPLS model.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Spectral data.
    y : ndarray of shape (n_samples,)
        Target values.
    n_components : int, default=10
        Number of final PLS components.
    **kwargs : dict
        Additional arguments passed to OPLSModel.

    Returns
    -------
    model : OPLSModel
        Fitted OPLS model.
    """
    model = OPLSModel(n_components=n_components, **kwargs)
    model.fit(X, y)
    return model


def optimize_n_components(
    X: np.ndarray,
    y: np.ndarray,
    max_components: int = 20,
    cv: int = 5,
    model_type: str = "plsr",
    scale: bool = True,
) -> int:
    """Find optimal n_components for PLSR via cross-validation.

    Evaluates 1 to max_components using MSE and picks the number of
    components that minimises MSE (or the simplest model within one
    standard error of the minimum — "one-SE rule").

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Spectral data.
    y : ndarray of shape (n_samples,)
        Target values.
    max_components : int, default=20
        Maximum number of components to evaluate.
    cv : int, default=5
        Number of cross-validation folds.
    model_type : str, default="plsr"
        Model type. Only "plsr" is currently supported.
    scale : bool, default=True
        Whether each cross-validation model standardises X using statistics
        fitted inside its training fold. The response is not scaled.

    Returns
    -------
    best_n : int
        Optimal number of components.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()

    max_components = min(max_components, X.shape[1], X.shape[0] - 1)
    max_components = max(1, max_components)

    cv_scores = []
    for n in range(1, max_components + 1):
        model = (
            Pipeline([
                ("scale", StandardScaler()),
                ("pls", PLSRegression(n_components=n, scale=False)),
            ])
            if scale
            else PLSRegression(n_components=n, scale=False)
        )
        try:
            scores = cross_val_score(
                model, X, y, cv=cv, scoring="neg_mean_squared_error"
            )
            cv_scores.append(-scores.mean())
        except Exception:
            cv_scores.append(np.inf)

    cv_scores = np.array(cv_scores)
    if np.all(np.isinf(cv_scores)):
        return 1

    # Find minimum MSE
    min_idx = np.argmin(cv_scores)
    min_mse = cv_scores[min_idx]

    # One-SE rule: simplest model within 1 SE of minimum
    best_model = (
        Pipeline([
            ("scale", StandardScaler()),
            ("pls", PLSRegression(n_components=min_idx + 1, scale=False)),
        ])
        if scale
        else PLSRegression(n_components=min_idx + 1, scale=False)
    )
    best_fold_scores = -cross_val_score(
        best_model, X, y, cv=cv, scoring="neg_mean_squared_error"
    )
    se = np.std(best_fold_scores, ddof=1) / np.sqrt(cv)
    threshold = min_mse + se

    candidates = np.where(cv_scores <= threshold)[0]
    # Pick the simplest (fewest components) among candidates
    best_n = int(candidates[0]) + 1 if len(candidates) > 0 else int(min_idx) + 1

    return max(1, best_n)


def get_model_options() -> Dict[str, Dict[str, Any]]:
    """Get descriptions of available PLS family models.

    Returns
    -------
    options : dict
        Mapping from model name to description, class, and usage hint.
    """
    return {
        "PLSR": {
            "description": (
                "Partial Least Squares Regression. "
                "Projects X and y to a latent space, maximising covariance. "
                "Best for: quantitative prediction with many collinear predictors."
            ),
            "class": PLSRModel,
            "builder": build_plsr,
            "example": (
                'model = build_plsr(X, y, n_components=10)\n'
                'preds = model.predict(X_new)'
            ),
        },
        "PLS-DA": {
            "description": (
                "PLS Discriminant Analysis. "
                "Classification via PLSR on dummy-coded responses. "
                "Best for: binary and multi-class classification with "
                "high-dimensional spectral data."
            ),
            "class": PLSDAModel,
            "builder": build_pls_da,
            "example": (
                'model = build_pls_da(X, y, n_components=5)\n'
                'preds = model.predict(X_new)'
            ),
        },
        "PCR": {
            "description": (
                "Principal Component Regression. "
                "PCA dimensionality reduction followed by linear regression. "
                "Best for: when interpretable latent factors are desired."
            ),
            "class": PCRModel,
            "builder": build_pcr,
            "example": (
                'model = build_pcr(X, y, n_components=10)\n'
                'preds = model.predict(X_new)'
            ),
        },
        "OPLS": {
            "description": (
                "Orthogonal PLS (simplified). "
                "Removes variation in X orthogonal to y before PLS fitting. "
                "Best for: improving interpretability by separating "
                "predictive from orthogonal variation."
            ),
            "class": OPLSModel,
            "builder": build_opls,
            "example": (
                'model = build_opls(X, y, n_components=5)\n'
                'preds = model.predict(X_new)'
            ),
        },
    }

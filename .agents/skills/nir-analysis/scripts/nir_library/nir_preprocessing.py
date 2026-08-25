"""
nir_preprocessing.py — Spectral preprocessing for NIR spectroscopy.

Provides 21+ preprocessing methods across 6 categories, all following the
single-dispatch pattern (ndarray, Spectrum, SpectrumCollection) and providing
sklearn-compatible Transformer classes for use in sklearn.pipeline.Pipeline.

Categories
----------
- Scatter Correction: SNV, MSC, RNV
- Smoothing: Savitzky-Golay, moving average, Gaussian, wavelet denoising
- Baseline Correction: ALS, polynomial, continuum removal
- Derivatives: Norris (gap-segment), SG derivative, 2nd derivative
- Normalization: min-max, vector (L2), area, mean centering, auto-scaling
- Advanced: detrend, OSC (optional), EPO (optional)
"""

from __future__ import annotations

import warnings
from functools import singledispatch, wraps
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import signal, sparse
from scipy.sparse import linalg as splinalg

# ── Import nir_core (canonical data contract) ────────────────────────────
try:  # Package import
    from .nir_core import Spectrum, SpectrumCollection
except ImportError:  # Direct module import for standalone use
    from nir_core import Spectrum, SpectrumCollection

# Optional: pywt for wavelet denoising
try:
    import pywt  # noqa: F401

    _HAS_PYWT = True
except ImportError:
    _HAS_PYWT = False


# ═══════════════════════════════════════════════════════════════════════════════
# Helper: singledispatch decorator for spectral dispatch
# ═══════════════════════════════════════════════════════════════════════════════


def _spectral_dispatch(core_func: Callable) -> Callable:
    """Wrap a core preprocessing function with singledispatch.

    The *core_func* must accept a 2-D ``ndarray`` of shape
    ``(n_samples, n_wavelengths)`` as its first positional argument and return
    a 2-D ``ndarray`` of the same shape.

    The returned singledispatch function automatically handles:

    * ``ndarray`` — 2-D passed through; 1-D reshaped to ``(1, n)``, then
      squeezed back to 1-D.
    * ``Spectrum`` — ``y`` values are extracted, processed, and a new
      ``Spectrum`` is returned.
    * ``SpectrumCollection`` — each contained ``Spectrum`` is processed
      individually.

    Parameters
    ----------
    core_func : callable
        Function operating on 2-D ndarrays.

    Returns
    -------
    callable
        Singledispatch wrapper preserving the original name and docstring.
    """

    @singledispatch
    def wrapper(data, *args, **kwargs):
        raise TypeError(
            f"{core_func.__name__} not supported for {type(data).__name__}. "
            "Expected ndarray, Spectrum, or SpectrumCollection."
        )

    @wrapper.register(np.ndarray)
    def _ndarray(data, *args, **kwargs):
        if data.ndim == 0:
            raise ValueError("Input must be 1-D or 2-D, got 0-D scalar")
        if data.ndim == 1:
            # Single spectrum as 1-D array → process then squeeze back
            result = core_func(data[np.newaxis, :], *args, **kwargs)
            return result[0]
        return core_func(data, *args, **kwargs)

    @wrapper.register(Spectrum)
    def _spectrum(spec, *args, **kwargs):
        X = spec.y.reshape(1, -1)
        X_new = core_func(X, *args, **kwargs)
        return Spectrum(
            x=spec.x.copy(), y=X_new[0], metadata=dict(spec.metadata)
        )

    @wrapper.register(SpectrumCollection)
    def _collection(coll, *args, **kwargs):
        return SpectrumCollection(
            [wrapper(spec, *args, **kwargs) for spec in coll]
        )

    # Preserve identity
    wrapper.__name__ = core_func.__name__
    wrapper.__qualname__ = core_func.__qualname__
    wrapper.__doc__ = core_func.__doc__
    wrapper.__wrapped__ = core_func

    return wrapper


def _process_collection_jointly(
    coll: SpectrumCollection, core_func: Callable, *args, **kwargs
) -> SpectrumCollection:
    """Apply a sample-wise fitted operation jointly to a collection."""
    if len(coll) == 0:
        return SpectrumCollection()
    x_ref = np.asarray(coll[0].x)
    for spec in coll:
        if not np.array_equal(np.asarray(spec.x), x_ref):
            raise ValueError("All spectra must share the same spectral axis")
    X = np.vstack([np.asarray(spec.y, dtype=float) for spec in coll])
    transformed = core_func(X, *args, **kwargs)
    return SpectrumCollection(
        [
            Spectrum(
                x=np.asarray(spec.x).copy(),
                y=transformed[index].copy(),
                metadata=dict(spec.metadata),
            )
            for index, spec in enumerate(coll)
        ]
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Scatter Correction (3 methods)
# ═══════════════════════════════════════════════════════════════════════════════


# ── SNV ───────────────────────────────────────────────────────────────────────


def _snv_core(X: np.ndarray) -> np.ndarray:
    """Core SNV: (y - mean(y)) / std(y) per spectrum."""
    mean = np.nanmean(X, axis=1, keepdims=True)
    std = np.nanstd(X, axis=1, keepdims=True)
    # Avoid division by zero — leave spectra with zero variance as zeros
    std[std == 0] = 1.0
    return (X - mean) / std


@_spectral_dispatch
def snv(data) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply Standard Normal Variate (SNV) correction.

    Each spectrum is transformed as::

        y_corrected = (y - mean(y)) / std(y)

    The result has zero mean and unit variance per spectrum.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        SNV-corrected data (same type as input).
    """
    return _snv_core(data)


# ── MSC ───────────────────────────────────────────────────────────────────────


def _msc_core(
    X: np.ndarray, reference: Optional[np.ndarray] = None
) -> np.ndarray:
    """Core MSC: fit to reference, correct offset + slope."""
    if reference is None:
        reference = np.nanmean(X, axis=0)
    ref = reference.ravel()
    X_corrected = np.empty_like(X)
    for i in range(X.shape[0]):
        y = X[i]
        # Linear regression: y = a * ref + b  via least squares
        A = np.column_stack([ref, np.ones_like(ref)])
        coeffs, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        a, b = coeffs[0], coeffs[1]
        if abs(a) < 1e-15:
            # Degenerate: scale factor near zero → set to mean
            X_corrected[i] = np.full_like(y, np.nanmean(y) - b)
        else:
            X_corrected[i] = (y - b) / a
    return X_corrected


@_spectral_dispatch
def msc(
    data, reference: Optional[np.ndarray] = None
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply Multiplicative Scatter Correction (MSC).

    Each spectrum is linearly fitted to a reference spectrum (default: mean
    of all spectra) and corrected for multiplicative scaling and additive
    offset::

        y_corrected = (y - offset) / scale

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    reference : ndarray, optional
        Reference spectrum of shape ``(n_wavelengths,)``.  If ``None``, the
        mean of all spectra is used.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        MSC-corrected data (same type as input).
    """
    return _msc_core(data, reference=reference)


@msc.register(SpectrumCollection)
def _msc_collection(
    coll: SpectrumCollection, reference: Optional[np.ndarray] = None
) -> SpectrumCollection:
    return _process_collection_jointly(
        coll, _msc_core, reference=reference
    )


# ── RNV ───────────────────────────────────────────────────────────────────────


def _rnv_core(X: np.ndarray) -> np.ndarray:
    """Core RNV: median-based robust variant of SNV."""
    median = np.nanmedian(X, axis=1, keepdims=True)
    # MAD = median absolute deviation from median
    mad = np.nanmedian(np.abs(X - median), axis=1, keepdims=True)
    # Scale MAD to approximate std for normal distributions (factor 1.4826)
    mad_scaled = mad * 1.4826
    mad_scaled[mad_scaled == 0] = 1.0
    return (X - median) / mad_scaled


@_spectral_dispatch
def rnv(data) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply Robust Normal Variate (RNV) correction.

    Median-based version of SNV, more robust to outliers::

        y_corrected = (y - median(y)) / (1.4826 * MAD(y))

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        RNV-corrected data (same type as input).
    """
    return _rnv_core(data)


# ═══════════════════════════════════════════════════════════════════════════════
# Smoothing (4 methods)
# ═══════════════════════════════════════════════════════════════════════════════


# ── Savitzky-Golay ────────────────────────────────────────────────────────────


def _savgolay_core(
    X: np.ndarray, window_length: int = 11, polyorder: int = 2, deriv: int = 0
) -> np.ndarray:
    """Core Savitzky-Golay smoothing/derivative."""
    return signal.savgol_filter(
        X, window_length=window_length, polyorder=polyorder, deriv=deriv, axis=1
    )


@_spectral_dispatch
def savgolay(
    data, window_length: int = 11, polyorder: int = 2, deriv: int = 0
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply Savitzky-Golay filter for smoothing or derivative.

    Uses :func:`scipy.signal.savgol_filter`.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    window_length : int, default 11
        Length of the filter window (must be odd, > polyorder).
    polyorder : int, default 2
        Order of the polynomial to fit.
    deriv : int, default 0
        Order of the derivative (0 = smoothing only).

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Filtered data (same type as input).
    """
    return _savgolay_core(
        data, window_length=window_length, polyorder=polyorder, deriv=deriv
    )


# ── Moving average ────────────────────────────────────────────────────────────


def _moving_average_core(X: np.ndarray, window_length: int = 5) -> np.ndarray:
    """Core moving average filter."""
    kernel = np.ones(window_length) / window_length
    return signal.convolve2d(
        X, kernel[np.newaxis, :], mode="same", boundary="symm"
    )


@_spectral_dispatch
def moving_average(
    data, window_length: int = 5
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply moving-average smoothing.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    window_length : int, default 5
        Length of the averaging window.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Smoothed data (same type as input).
    """
    return _moving_average_core(data, window_length=window_length)


# ── Gaussian smoothing ────────────────────────────────────────────────────────


def _gaussian_smooth_core(X: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Core Gaussian smoothing via convolution."""
    # Build Gaussian kernel
    radius = max(1, int(4 * sigma + 0.5))
    kernel_x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (kernel_x / sigma) ** 2)
    kernel /= kernel.sum()
    return signal.convolve2d(
        X, kernel[np.newaxis, :], mode="same", boundary="symm"
    )


@_spectral_dispatch
def gaussian_smooth(
    data, sigma: float = 2.0
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply Gaussian smoothing via convolution.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    sigma : float, default 2.0
        Standard deviation of the Gaussian kernel (in wavelength points).

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Smoothed data (same type as input).
    """
    return _gaussian_smooth_core(data, sigma=sigma)


# ── Wavelet denoising ─────────────────────────────────────────────────────────


def _wavelet_denoise_core(
    X: np.ndarray,
    wavelet: str = "db4",
    level: Optional[int] = None,
    mode: str = "soft",
    threshold: Optional[float] = None,
) -> np.ndarray:
    """Core wavelet denoising with soft/hard thresholding."""
    if not _HAS_PYWT:
        raise ImportError(
            "pywt is required for wavelet denoising.  Install:  pip install pywt"
        )
    X_out = np.empty_like(X)
    for i in range(X.shape[0]):
        coeffs = pywt.wavedec(X[i], wavelet=wavelet, level=level)
        # Estimate noise sigma from finest-level detail coefficients
        sigma_noise = np.median(np.abs(coeffs[-1])) / 0.6745
        if threshold is None:
            # Universal threshold
            threshold = sigma_noise * np.sqrt(2 * np.log(len(X[i])))
        # Apply thresholding to all detail coefficients
        coeffs_thresh = list(coeffs)
        for j in range(1, len(coeffs_thresh)):
            if mode == "soft":
                coeffs_thresh[j] = pywt.threshold(
                    coeffs_thresh[j], threshold, mode="soft"
                )
            else:
                coeffs_thresh[j] = pywt.threshold(
                    coeffs_thresh[j], threshold, mode="hard"
                )
        X_out[i] = pywt.waverec(coeffs_thresh, wavelet=wavelet)[: X.shape[1]]
    return X_out


@_spectral_dispatch
def wavelet_denoise(
    data,
    wavelet: str = "db4",
    level: Optional[int] = None,
    mode: str = "soft",
    threshold: Optional[float] = None,
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply wavelet denoising with soft/hard thresholding.

    Requires the optional ``pywt`` package.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    wavelet : str, default ``"db4"``
        Wavelet family (e.g., ``"db4"``, ``"sym8"``, ``"coif5"``).
    level : int, optional
        Decomposition level (default: ``pywt.dwt_max_level``).
    mode : str, default ``"soft"``
        Thresholding mode (``"soft"`` or ``"hard"``).
    threshold : float, optional
        Threshold value.  If ``None``, the universal threshold
        ``sigma * sqrt(2 * log(N))`` is used.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Denoised data (same type as input).
    """
    return _wavelet_denoise_core(
        data, wavelet=wavelet, level=level, mode=mode, threshold=threshold
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Baseline Correction (3 methods)
# ═══════════════════════════════════════════════════════════════════════════════


# ── ALS (Asymmetric Least Squares) ────────────────────────────────────────────


def _als_baseline_core(
    X: np.ndarray, lam: float = 1e5, p: float = 0.01, n_iter: int = 10
) -> np.ndarray:
    """Core ALS baseline correction using Whittaker smoother.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_wavelengths)
    lam : float, default 1e5
        Smoothness parameter (larger = smoother baseline).
    p : float, default 0.01
        Asymmetry parameter (probability of a point being a peak).
    n_iter : int, default 10
        Number of iterations.

    Returns
    -------
    ndarray, shape (n_samples, n_wavelengths)
        Baseline-corrected data (X - baseline).
    """
    n = X.shape[1]
    # Second-order difference matrix
    D = sparse.diags(
        [1, -2, 1], [0, 1, 2], shape=(n - 2, n), format="csr", dtype=float
    )
    DTD = D.T @ D

    baselines = np.empty_like(X)
    for i in range(X.shape[0]):
        y = X[i]
        # Initial weights: all ones
        w = np.ones(n)
        z = np.zeros(n)
        for _ in range(n_iter):
            W = sparse.diags(w, format="csr")
            A = W + lam * DTD
            b = W @ y
            try:
                z = splinalg.spsolve(A, b)
            except splinalg.ArithmeticError:
                # Fallback to dense solver for small n
                if n < 500:
                    z_dense = np.linalg.solve(A.toarray(), b)
                    z = z_dense
                else:
                    # Return zeros as fallback
                    z = np.zeros(n)
            # Update weights: data above baseline → low weight (p)
            #                   data below baseline → high weight (1-p)
            w_new = np.where(y > z, p, 1 - p)
            if np.allclose(w, w_new):
                break  # converged
            w = w_new
        baselines[i] = z

    return X - baselines


@_spectral_dispatch
def als_baseline(
    data, lam: float = 1e5, p: float = 0.01, n_iter: int = 10
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply Asymmetric Least Squares (ALS) baseline correction.

    Uses the Whittaker smoother with asymmetric weighting to estimate and
    subtract a baseline.  Peaks (data above baseline) get low weight and
    do not influence the baseline estimate.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    lam : float, default 1e5
        Smoothness parameter (larger = smoother baseline).
    p : float, default 0.01
        Asymmetry parameter (probability of a point being a peak).
    n_iter : int, default 10
        Number of ALS iterations.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Baseline-corrected data (same type as input).
    """
    return _als_baseline_core(data, lam=lam, p=p, n_iter=n_iter)


# ── Polynomial baseline ───────────────────────────────────────────────────────


def _polynomial_baseline_core(
    X: np.ndarray, polyorder: int = 2, regions: Optional[List[Tuple[int, int]]] = None
) -> np.ndarray:
    """Core polynomial baseline correction.

    Fits a polynomial to the baseline regions (or the entire spectrum) and
    subtracts the fit.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_wavelengths)
    polyorder : int, default 2
        Polynomial order.
    regions : list of (int, int), optional
        Index ranges to use for fitting, e.g., ``[(0, 100), (500, 700)]``.
        If ``None``, the full spectrum is used.

    Returns
    -------
    ndarray, shape (n_samples, n_wavelengths)
        Baseline-corrected data.
    """
    n_spectra, n_wavelengths = X.shape
    x_idx = np.arange(n_wavelengths)

    if regions:
        # Concatenate specified regions
        fit_mask = np.zeros(n_wavelengths, dtype=bool)
        for start, end in regions:
            fit_mask[start:end] = True
        x_fit = x_idx[fit_mask]
    else:
        x_fit = x_idx
        fit_mask = np.ones(n_wavelengths, dtype=bool)

    baselines = np.empty_like(X)
    for i in range(n_spectra):
        y = X[i]
        coeffs = np.polyfit(x_fit, y[fit_mask], polyorder)
        baseline = np.polyval(coeffs, x_idx)
        baselines[i] = baseline

    return X - baselines


@_spectral_dispatch
def polynomial_baseline(
    data,
    polyorder: int = 2,
    regions: Optional[List[Tuple[int, int]]] = None,
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply polynomial baseline correction.

    A polynomial is fitted to specified baseline regions (or the full
    spectrum) and subtracted, correcting for baseline drift.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    polyorder : int, default 2
        Polynomial order.
    regions : list of (int, int), optional
        Index ranges for baseline fitting, e.g., ``[(0, 50), (400, 500)]``.
        If ``None``, the full spectrum is used.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Baseline-corrected data (same type as input).
    """
    return _polynomial_baseline_core(data, polyorder=polyorder, regions=regions)


# ── Continuum removal ─────────────────────────────────────────────────────────


def _continuum_removal_core(X: np.ndarray) -> np.ndarray:
    """Core continuum removal via convex hull.

    The continuum (convex upper envelope) is estimated and divided from the
    spectrum.  This is typically used for reflectance spectra.
    """
    from scipy.spatial import ConvexHull

    n_spectra, n_wavelengths = X.shape
    x_idx = np.arange(n_wavelengths, dtype=float)
    corrected = np.empty_like(X)

    for i in range(n_spectra):
        y = X[i]
        if np.all(np.isnan(y)):
            corrected[i] = y
            continue

        # Build points for convex hull
        points = np.column_stack([x_idx, y])

        # Handle degenerate cases: constant or near-constant spectra
        if np.ptp(y) < 1e-15:
            corrected[i] = np.ones_like(y)
            continue

        try:
            hull = ConvexHull(points)
        except Exception:
            # If convex hull fails, return input unchanged
            corrected[i] = y
            continue

        # Get hull vertices sorted by x
        verts = hull.vertices
        verts = verts[np.argsort(points[verts, 0])]

        # Build upper hull: from leftmost vertex to rightmost, only take
        # vertices with increasing x that form the upper envelope
        upper_x = []
        upper_y = []
        for v in verts:
            vx = points[v, 0]
            vy = points[v, 1]
            if not upper_x or vx > upper_x[-1]:
                # Check if this vertex is part of the upper hull
                # (y_new should be >= linearly interpolated y from previous)
                if len(upper_x) >= 2:
                    # Linear interpolation at vx between last two upper hull points
                    x1, x2 = upper_x[-2], upper_x[-1]
                    y1, y2 = upper_y[-2], upper_y[-1]
                    if x2 > x1:
                        y_interp = y1 + (y2 - y1) * (vx - x1) / (x2 - x1)
                        if vy < y_interp:
                            continue  # Skip lower hull vertices
                upper_x.append(vx)
                upper_y.append(vy)

        # Interpolate continuum at all wavelength positions
        if len(upper_x) < 2:
            continuum = np.full(n_wavelengths, np.nanmax(y))
        else:
            continuum = np.interp(x_idx, upper_x, upper_y)

        # Avoid division by zero
        continuum = np.maximum(continuum, 1e-15)
        corrected[i] = y / continuum

    return corrected


@_spectral_dispatch
def continuum_removal(
    data,
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply continuum removal (convex hull normalisation).

    The convex upper envelope (continuum) is estimated from the spectrum and
    the spectrum is divided by it.  This normalises the spectrum to a baseline
    of 1, emphasising absorption features.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Continuum-removed data (same type as input).
    """
    return _continuum_removal_core(data)


# ═══════════════════════════════════════════════════════════════════════════════
# Derivatives (3 methods)
# ═══════════════════════════════════════════════════════════════════════════════


# ── Norris derivative (gap-segment) ───────────────────────────────────────────


def _norris_derivative_core(
    X: np.ndarray, gap: int = 1, segment_width: int = 3
) -> np.ndarray:
    """Core Norris (gap-segment) derivative.

    Averages over *segment_width* points (smoothing), then computes
    differences over *gap* points.
    """
    # Smooth first: moving average
    kernel = np.ones(segment_width) / segment_width
    X_smooth = signal.convolve2d(
        X, kernel[np.newaxis, :], mode="same", boundary="symm"
    )
    # Then difference over gap
    if gap >= X.shape[1]:
        return np.zeros_like(X)
    X_deriv = (X_smooth[:, gap:] - X_smooth[:, :-gap]) / gap
    # Pad to original length
    pad_before = gap // 2
    pad_after = X.shape[1] - X_deriv.shape[1] - pad_before
    X_deriv = np.pad(
        X_deriv, ((0, 0), (pad_before, pad_after)), mode="edge"
    )
    return X_deriv


@_spectral_dispatch
def norris_derivative(
    data, gap: int = 1, segment_width: int = 3
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply Norris gap-segment derivative.

    The spectrum is first smoothed by averaging over *segment_width* points,
    then the derivative is computed as the difference over *gap* points::

        y'(i) ≈ (y_smooth(i + gap) - y_smooth(i)) / gap

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    gap : int, default 1
        Gap between segments for difference computation.
    segment_width : int, default 3
        Width of each segment for averaging.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Derivative data (same type as input).
    """
    return _norris_derivative_core(
        data, gap=gap, segment_width=segment_width
    )


# ── SG derivative ─────────────────────────────────────────────────────────────


@_spectral_dispatch
def sg_derivative(
    data, window_length: int = 11, polyorder: int = 2, deriv: int = 1
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Compute derivative via Savitzky-Golay filter.

    Wrapper around :func:`savgolay` with ``deriv > 0``.  This is the most
    common method for NIR derivative computation.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    window_length : int, default 11
        Filter window length (must be odd, > polyorder).
    polyorder : int, default 2
        Polynomial order.
    deriv : int, default 1
        Derivative order (1 = first, 2 = second, etc.).

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Derivative data (same type as input).
    """
    return _savgolay_core(
        data, window_length=window_length, polyorder=polyorder, deriv=deriv
    )


# ── 2nd derivative ────────────────────────────────────────────────────────────


@_spectral_dispatch
def second_derivative(
    data,
    method: str = "sg",
    window_length: int = 11,
    polyorder: int = 3,
    gap: int = 2,
    segment_width: int = 3,
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Compute the second derivative.

    Two methods are available:

    * ``"sg"`` (default) — Savitzky-Golay with ``deriv=2``.
    * ``"norris"`` — Norris gap-segment derivative applied twice.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    method : str, default ``"sg"``
        ``"sg"`` or ``"norris"``.
    window_length : int, default 11
        SG window length (SG method only).
    polyorder : int, default 3
        SG polynomial order (SG method only; ≥ 3 for 2nd derivative).
    gap : int, default 2
        Norris gap (Norris method only).
    segment_width : int, default 3
        Norris segment width (Norris method only).

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Second-derivative data (same type as input).
    """
    if method == "sg":
        return _savgolay_core(
            data,
            window_length=window_length,
            polyorder=polyorder,
            deriv=2,
        )
    elif method == "norris":
        # Apply Norris derivative twice
        d1 = _norris_derivative_core(data, gap=gap, segment_width=segment_width)
        return _norris_derivative_core(d1, gap=gap, segment_width=segment_width)
    else:
        raise ValueError(f"Unknown second derivative method: {method!r}")


# ── Gradient derivative ───────────────────────────────────────────────────────


def _gradient_derivative_core(X: np.ndarray, deriv: int = 1) -> np.ndarray:
    """Core gradient derivative via np.gradient (preserves spectrum length).

    Unlike SG/Norris derivatives which smooth the data, np.gradient computes
    central differences directly without smoothing.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_wavelengths)
        Input spectral data.
    deriv : int, default 1
        Derivative order (1 = first, 2 = second, etc.).

    Returns
    -------
    ndarray of shape (n_samples, n_wavelengths)
        Derivative data (same shape as input).
    """
    result = X.astype(float)
    for _ in range(deriv):
        result = np.gradient(result, axis=1)
    return result


@_spectral_dispatch
def gradient_derivative(
    data, deriv: int = 1
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Compute derivative using np.gradient (preserves spectrum length).

    Unlike SG/Norris derivatives which smooth the data, np.gradient computes
    central differences directly without smoothing.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    deriv : int, default 1
        Derivative order (1 = first, 2 = second, etc.).

    Returns
    -------
    Same type as input
        Derivative data (same shape as input).

    Notes
    -----
    - Preserves the number of wavelength points (unlike finite-difference methods)
    - No smoothing is applied — noisy input produces noisy derivatives
    - For derivative + smoothing, use sg_derivative() instead
    """
    return _gradient_derivative_core(data, deriv=deriv)


# ═══════════════════════════════════════════════════════════════════════════════
# Normalization (5 methods)
# ═══════════════════════════════════════════════════════════════════════════════


def _minmax_normalize_core(X: np.ndarray) -> np.ndarray:
    """Core min-max normalization to [0, 1]."""
    x_min = np.nanmin(X, axis=1, keepdims=True)
    x_max = np.nanmax(X, axis=1, keepdims=True)
    ranges = x_max - x_min
    ranges[ranges == 0] = 1.0  # avoid division by zero
    return (X - x_min) / ranges


@_spectral_dispatch
def minmax_normalize(
    data,
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply min-max normalisation to the range [0, 1].

    Each spectrum is scaled as::

        y_normalised = (y - min(y)) / (max(y) - min(y))

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Normalised data (same type as input).
    """
    return _minmax_normalize_core(data)


def _vector_normalize_core(X: np.ndarray) -> np.ndarray:
    """Core vector (L2) normalization."""
    norms = np.sqrt(np.nansum(X**2, axis=1, keepdims=True))
    norms[norms == 0] = 1.0  # avoid division by zero
    return X / norms


@_spectral_dispatch
def vector_normalize(
    data,
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply vector (L2) normalisation.

    Each spectrum is scaled to unit Euclidean norm::

        y_normalised = y / sqrt(sum(y^2))

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Normalised data (same type as input).
    """
    return _vector_normalize_core(data)


def _area_normalize_core(X: np.ndarray) -> np.ndarray:
    """Core area normalization (unit area under curve)."""
    areas = np.nansum(np.abs(X), axis=1, keepdims=True)
    areas[areas == 0] = 1.0  # avoid division by zero
    return X / areas


@_spectral_dispatch
def area_normalize(
    data,
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply area normalisation (unit area under the curve).

    Each spectrum is normalised so the sum of absolute intensities is 1::

        y_normalised = y / sum(|y|)

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Normalised data (same type as input).
    """
    return _area_normalize_core(data)


def _mean_center_core(X: np.ndarray) -> np.ndarray:
    """Center every variable using the across-sample mean."""
    return X - np.nanmean(X, axis=0, keepdims=True)


@_spectral_dispatch
def mean_center(
    data,
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply mean centering.

    Subtracts the across-sample mean of each spectral variable::

        X_centered = X - mean(X, axis=0)

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Mean-centered data (same type as input).
    """
    return _mean_center_core(data)


@mean_center.register(SpectrumCollection)
def _mean_center_collection(coll: SpectrumCollection) -> SpectrumCollection:
    return _process_collection_jointly(coll, _mean_center_core)


def _auto_scale_core(X: np.ndarray) -> np.ndarray:
    """Scale every variable using across-sample mean and variance."""
    mean = np.nanmean(X, axis=0, keepdims=True)
    std = np.nanstd(X, axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (X - mean) / std


@_spectral_dispatch
def auto_scale(
    data,
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply auto-scaling (mean centering + unit variance).

    Applies standard chemometric column-wise auto-scaling::

        X_scaled = (X - mean(X, axis=0)) / std(X, axis=0)

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Auto-scaled data (same type as input).
    """
    return _auto_scale_core(data)


@auto_scale.register(SpectrumCollection)
def _auto_scale_collection(coll: SpectrumCollection) -> SpectrumCollection:
    return _process_collection_jointly(coll, _auto_scale_core)


# ═══════════════════════════════════════════════════════════════════════════════
# Advanced (3 methods)
# ═══════════════════════════════════════════════════════════════════════════════


# ── Detrend ───────────────────────────────────────────────────────────────────


def _detrend_core(
    X: np.ndarray, order: int = 1
) -> np.ndarray:
    """Core detrend: subtract linear (order=1) or quadratic (order=2) fit."""
    n_wavelengths = X.shape[1]
    x_idx = np.arange(n_wavelengths, dtype=float)
    # Design matrix
    if order == 1:
        design = np.column_stack([np.ones(n_wavelengths), x_idx])
    elif order == 2:
        design = np.column_stack(
            [np.ones(n_wavelengths), x_idx, x_idx**2]
        )
    else:
        raise ValueError(f"Detrend order must be 1 or 2, got {order}")

    # Least squares: X @ coeffs = design @ ...
    # coeffs shape (n_spectra, order+1)
    coeffs, _, _, _ = np.linalg.lstsq(design, X.T, rcond=None)
    trend = (design @ coeffs).T
    return X - trend


@_spectral_dispatch
def detrend(
    data, order: int = 1
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Remove linear or quadratic trend from spectra.

    Fits a polynomial (order=1 linear, order=2 quadratic) to each spectrum
    and subtracts the fit, removing baseline drift.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    order : int, default 1
        Polynomial order (1 = linear, 2 = quadratic).

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Detrended data (same type as input).
    """
    return _detrend_core(data, order=order)


# ── OSC (Orthogonal Signal Correction) ────────────────────────────────────────


def _osc_core(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    n_components: int = 1,
) -> np.ndarray:
    """Core OSC: remove systematic variation orthogonal to y.

    Implements the Wold et al. algorithm for Orthogonal Signal Correction.
    Requires a target vector *y* to identify components orthogonal to the
    response.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_wavelengths)
    y : ndarray, shape (n_samples,), optional
        Response vector.  If ``None``, X is returned unchanged.
    n_components : int, default 1
        Number of OSC components to remove.

    Returns
    -------
    ndarray, shape (n_samples, n_wavelengths)
        OSC-corrected X.
    """
    if y is None:
        warnings.warn(
            "OSC requires a target vector y. Returning X unchanged."
        )
        return X.copy()

    X_osc = X.copy().astype(float)
    y_vec = y.ravel().astype(float)
    n_samples = X.shape[0]

    # Centre X and y
    X_mean = np.nanmean(X_osc, axis=0)
    y_mean = np.nanmean(y_vec)
    X_c = X_osc - X_mean
    y_c = y_vec - y_mean

    # Check that y has variance
    if np.std(y_c) < 1e-15:
        return X_osc

    for _ in range(n_components):
        # Projection orthogonal to y: M = I - y(y'y)^{-1}y'
        # Actually: t = X * w where w is the direction most orthogonal to y
        # Simplified: first PC of X orthogonalised against y

        # 1. Compute PCA of X_c
        U, s, Vt = np.linalg.svd(X_c, full_matrices=False)
        t = U[:, 0] * s[0]  # first score

        # 2. Orthogonalise t with respect to y
        t_ortho = t - np.dot(y_c, t) * y_c / np.dot(y_c, y_c)

        # 3. Compute weight vector
        w = X_c.T @ t_ortho
        w_norm = np.linalg.norm(w)
        if w_norm < 1e-15:
            break
        w = w / w_norm

        # 4. Compute new score
        t_new = X_c @ w

        # 5. Compute loading
        p = X_c.T @ t_new / (t_new @ t_new)

        # 6. Remove orthogonal component
        X_c = X_c - np.outer(t_new, p)

    # Restore mean
    return X_c + X_mean


@_spectral_dispatch
def osc(
    data,
    y: Optional[np.ndarray] = None,
    n_components: int = 1,
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply Orthogonal Signal Correction (OSC).

    Removes systematic variation in X that is orthogonal to the response
    variable *y*, using the Wold et al. algorithm.

    .. note::
       OSC requires a target vector *y*.  When passed to a :class:`Spectrum`
       or :class:`SpectrumCollection`, *y* is not available in the core
       function — use the ndarray interface with *y* for OSC.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    y : ndarray, optional
        Response vector, shape ``(n_samples,)``.
    n_components : int, default 1
        Number of OSC components to remove.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        OSC-corrected data (same type as input).
    """
    return _osc_core(data, y=y, n_components=n_components)


# ── EPO (External Parameter Orthogonalization) ────────────────────────────────


def _epo_core(
    X: np.ndarray,
    E: Optional[np.ndarray] = None,
    n_components: int = 1,
) -> np.ndarray:
    """Core EPO: remove known external parameter variation.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_wavelengths)
        Input spectra.
    E : ndarray, shape (n_wavelengths, n_external), optional
        External parameter matrix, each column being a known perturbation
        spectrum.  If ``None``, X is returned unchanged.
    n_components : int, default 1
        Number of components to remove.

    Returns
    -------
    ndarray, shape (n_samples, n_wavelengths)
        EPO-corrected X.
    """
    if E is None:
        warnings.warn(
            "EPO requires an external parameter matrix E. "
            "Returning X unchanged."
        )
        return X.copy()

    # Compute the projection matrix onto the external parameter space
    # P = E(E'E)^{-1}E'
    try:
        EtE_inv = np.linalg.inv(E.T @ E)
    except np.linalg.LinAlgError:
        # Singular: use pseudo-inverse
        EtE_inv = np.linalg.pinv(E.T @ E)
    P = E @ EtE_inv @ E.T

    # Apply correction for the desired number of components
    # Full EPO: X_corrected = X - X * P
    # For n_components < rank(E), use truncated SVD
    if n_components < E.shape[1]:
        U, s, Vt = np.linalg.svd(E, full_matrices=False)
        U_trunc = U[:, :n_components]
        P_trunc = U_trunc @ U_trunc.T
        return X - X @ P_trunc

    return X - X @ P


@_spectral_dispatch
def epo(
    data,
    E: Optional[np.ndarray] = None,
    n_components: int = 1,
) -> Union[np.ndarray, Spectrum, SpectrumCollection]:
    """Apply External Parameter Orthogonalization (EPO).

    Removes known external parameter variation (e.g., temperature, humidity)
    from spectra by projecting onto the external parameter space and
    subtracting.

    .. note::
       EPO requires an external parameter matrix *E*.  Use the ndarray
       interface with *E* for this correction.

    Parameters
    ----------
    data : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    E : ndarray, optional
        External parameter matrix, shape ``(n_wavelengths, n_external)``,
        where each column is a known perturbation spectrum.
    n_components : int, default 1
        Number of components to remove.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        EPO-corrected data (same type as input).
    """
    return _epo_core(X=data, E=E, n_components=n_components)


# ═══════════════════════════════════════════════════════════════════════════════
# Utility functions
# ═══════════════════════════════════════════════════════════════════════════════

_PREPROCESSING_OPTIONS: Dict[str, str] = {
    # Scatter Correction
    "snv": "Standard Normal Variate — zero mean, unit variance per spectrum",
    "msc": "Multiplicative Scatter Correction — fit to reference, correct offset + slope",
    "rnv": "Robust Normal Variate — median-based SNV, robust to outliers",
    # Smoothing
    "savgolay": "Savitzky-Golay filter — polynomial smoothing via convolution",
    "moving_average": "Moving average — simple sliding window mean",
    "gaussian_smooth": "Gaussian smoothing — convolution with Gaussian kernel",
    "wavelet_denoise": "Wavelet denoising — soft/hard thresholding with pywt",
    # Baseline Correction
    "als_baseline": "ALS baseline — Asymmetric Least Squares (Whittaker smoother)",
    "polynomial_baseline": "Polynomial baseline — fit and subtract polynomial baseline",
    "continuum_removal": "Continuum removal — convex hull normalisation",
    # Derivatives
    "norris_derivative": "Norris derivative — gap-segment derivative",
    "sg_derivative": "SG derivative — Savitzky-Golay derivative (deriv ≥ 1)",
    "second_derivative": "Second derivative — SG (deriv=2) or double Norris",
    "gradient_derivative": "Gradient derivative — central differences via np.gradient (preserves length)",
    # Normalization
    "minmax_normalize": "Min-max normalisation — scale to [0, 1]",
    "vector_normalize": "Vector normalisation — unit L2 norm",
    "area_normalize": "Area normalisation — unit area under curve",
    "mean_center": "Mean centering — subtract each variable's training mean",
    "auto_scale": "Auto-scaling — center and scale each variable across samples",
    # Advanced
    "detrend": "Detrend — subtract linear or quadratic fit",
    "osc": "OSC — Orthogonal Signal Correction (requires y)",
    "epo": "EPO — External Parameter Orthogonalization (requires E)",
}

# Map of method names to functions
_METHOD_MAP: Dict[str, Callable] = {
    "snv": snv,
    "msc": msc,
    "rnv": rnv,
    "savgolay": savgolay,
    "moving_average": moving_average,
    "gaussian_smooth": gaussian_smooth,
    "wavelet_denoise": wavelet_denoise,
    "als_baseline": als_baseline,
    "polynomial_baseline": polynomial_baseline,
    "continuum_removal": continuum_removal,
    "norris_derivative": norris_derivative,
    "sg_derivative": sg_derivative,
    "second_derivative": second_derivative,
    "gradient_derivative": gradient_derivative,
    "minmax_normalize": minmax_normalize,
    "vector_normalize": vector_normalize,
    "area_normalize": area_normalize,
    "mean_center": mean_center,
    "auto_scale": auto_scale,
    "detrend": detrend,
    "osc": osc,
    "epo": epo,
}


def get_preprocessing_options() -> Dict[str, str]:
    """Return a dictionary of all available preprocessing methods.

    Each entry maps a method key (used in :func:`apply_preprocessing`) to
    a short description.

    Returns
    -------
    dict
        ``{method_name: description, ...}`` — 21 entries.
    """
    return dict(_PREPROCESSING_OPTIONS)


def apply_preprocessing(
    spectra: Any,
    methods: List[Union[str, Tuple[str, Dict[str, Any]]]],
) -> Any:
    """Apply a chain of preprocessing methods sequentially.

    Parameters
    ----------
    spectra : ndarray or Spectrum or SpectrumCollection
        Input spectral data.
    methods : list of str or list of (str, dict)
        List of preprocessing steps.  Each element is either a method name
        string (default parameters) or a ``(name, params_dict)`` tuple.

    Returns
    -------
    ndarray or Spectrum or SpectrumCollection
        Preprocessed data (same type as input).

    Examples
    --------
    >>> # Chain SNV → SG smoothing → min-max normalization
    >>> result = apply_preprocessing(spectra, [
    ...     "snv",
    ...     ("savgolay", {"window_length": 11, "polyorder": 2}),
    ...     "minmax_normalize",
    ... ])
    """
    result = spectra
    for i, method in enumerate(methods):
        if isinstance(method, str):
            name = method
            params: Dict[str, Any] = {}
        elif isinstance(method, (list, tuple)):
            name = method[0]
            params = method[1] if len(method) > 1 else {}
        else:
            raise TypeError(
                f"Each method must be a str or (str, dict), "
                f"got {type(method)} at index {i}"
            )

        func = _METHOD_MAP.get(name)
        if func is None:
            raise ValueError(
                f"Unknown preprocessing method: {name!r}. "
                f"Available: {', '.join(sorted(_METHOD_MAP))}"
            )

        result = func(result, **params)

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# sklearn-compatible Transformers
# ═══════════════════════════════════════════════════════════════════════════════
#
# Each transformer wraps a core preprocessing function in a sklearn-compatible
# ``BaseEstimator`` + ``TransformerMixin`` class, enabling use in
# ``sklearn.pipeline.Pipeline``.
#
# Stateless transformers (SNV, smoothing, derivatives, normalisation) have
# ``fit()`` that returns ``self``.  Stateful transformers (MSC, polynomial
# baseline with reference/regions) learn parameters in ``fit()``.
# ═══════════════════════════════════════════════════════════════════════════════

from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402


class SNVTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible SNV correction.

    Transformer wrapping :func:`snv`.  This is a stateless transform:
    ``fit()`` is a no-op.

    Parameters
    ----------
    None
    """

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _snv_core(X)


class MSCTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible MSC correction.

    The reference spectrum is learned from the training data during
    ``fit()``.

    Parameters
    ----------
    reference : ndarray, optional
        Fixed reference spectrum.  If ``None``, the mean of ``fit(X)``
        is used.
    """

    def __init__(self, reference: Optional[np.ndarray] = None):
        self.reference = reference
        self._ref: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        if self.reference is not None:
            self._ref = np.asarray(self.reference).ravel()
        else:
            self._ref = np.nanmean(X, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._ref is None:
            raise RuntimeError("MSCTransformer has not been fitted. Call fit() first.")
        return _msc_core(X, reference=self._ref)


class RNVTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible RNV correction.  Stateless."""

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _rnv_core(X)


class SGTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible Savitzky-Golay filter.

    Parameters
    ----------
    window_length : int, default 11
        Filter window length.
    polyorder : int, default 2
        Polynomial order.
    deriv : int, default 0
        Derivative order.
    """

    def __init__(
        self, window_length: int = 11, polyorder: int = 2, deriv: int = 0
    ):
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _savgolay_core(
            X,
            window_length=self.window_length,
            polyorder=self.polyorder,
            deriv=self.deriv,
        )


class MovingAverageTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible moving average smoother.

    Parameters
    ----------
    window_length : int, default 5
        Length of the averaging window.
    """

    def __init__(self, window_length: int = 5):
        self.window_length = window_length

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _moving_average_core(X, window_length=self.window_length)


class GaussianSmoothTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible Gaussian smoothing.

    Parameters
    ----------
    sigma : float, default 2.0
        Gaussian kernel sigma.
    """

    def __init__(self, sigma: float = 2.0):
        self.sigma = sigma

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _gaussian_smooth_core(X, sigma=self.sigma)


class WaveletDenoiseTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible wavelet denoising.

    Parameters
    ----------
    wavelet : str, default ``"db4"``
    level : int, optional
    mode : str, default ``"soft"``
    threshold : float, optional
    """

    def __init__(
        self,
        wavelet: str = "db4",
        level: Optional[int] = None,
        mode: str = "soft",
        threshold: Optional[float] = None,
    ):
        self.wavelet = wavelet
        self.level = level
        self.mode = mode
        self.threshold = threshold

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _wavelet_denoise_core(
            X,
            wavelet=self.wavelet,
            level=self.level,
            mode=self.mode,
            threshold=self.threshold,
        )


class ALSBaselineTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible ALS baseline correction.

    Parameters
    ----------
    lam : float, default 1e5
    p : float, default 0.01
    n_iter : int, default 10
    """

    def __init__(self, lam: float = 1e5, p: float = 0.01, n_iter: int = 10):
        self.lam = lam
        self.p = p
        self.n_iter = n_iter

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _als_baseline_core(
            X, lam=self.lam, p=self.p, n_iter=self.n_iter
        )


class PolynomialBaselineTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible polynomial baseline correction.

    Parameters
    ----------
    polyorder : int, default 2
    regions : list of (int, int), optional
    """

    def __init__(
        self,
        polyorder: int = 2,
        regions: Optional[List[Tuple[int, int]]] = None,
    ):
        self.polyorder = polyorder
        self.regions = regions

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _polynomial_baseline_core(
            X, polyorder=self.polyorder, regions=self.regions
        )


class ContinuumRemovalTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible continuum removal.  Stateless."""

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _continuum_removal_core(X)


class NorrisDerivativeTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible Norris gap-segment derivative.

    Parameters
    ----------
    gap : int, default 1
    segment_width : int, default 3
    """

    def __init__(self, gap: int = 1, segment_width: int = 3):
        self.gap = gap
        self.segment_width = segment_width

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _norris_derivative_core(
            X, gap=self.gap, segment_width=self.segment_width
        )


class SecondDerivativeTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible second derivative.

    Parameters
    ----------
    method : str, default ``"sg"``
    window_length : int, default 11
    polyorder : int, default 3
    gap : int, default 2
    segment_width : int, default 3
    """

    def __init__(
        self,
        method: str = "sg",
        window_length: int = 11,
        polyorder: int = 3,
        gap: int = 2,
        segment_width: int = 3,
    ):
        self.method = method
        self.window_length = window_length
        self.polyorder = polyorder
        self.gap = gap
        self.segment_width = segment_width

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _second_derivative_core(
            X,
            method=self.method,
            window_length=self.window_length,
            polyorder=self.polyorder,
            gap=self.gap,
            segment_width=self.segment_width,
        )


# Alias for second_derivative core
def _second_derivative_core(
    X: np.ndarray,
    method: str = "sg",
    window_length: int = 11,
    polyorder: int = 3,
    gap: int = 2,
    segment_width: int = 3,
) -> np.ndarray:
    """Internal second derivative implementation (used by transformer)."""
    if method == "sg":
        return _savgolay_core(
            X, window_length=window_length, polyorder=polyorder, deriv=2
        )
    elif method == "norris":
        d1 = _norris_derivative_core(X, gap=gap, segment_width=segment_width)
        return _norris_derivative_core(d1, gap=gap, segment_width=segment_width)
    else:
        raise ValueError(f"Unknown second derivative method: {method!r}")


class GradientDerivativeTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible gradient derivative via np.gradient.

    Unlike SG/Norris derivatives which smooth the data, np.gradient computes
    central differences directly without smoothing.

    Parameters
    ----------
    deriv : int, default 1
        Derivative order (1 = first, 2 = second, etc.).
    """

    def __init__(self, deriv: int = 1):
        self.deriv = deriv

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _gradient_derivative_core(X, deriv=self.deriv)


class MinMaxNormalizeTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible min-max normalisation.  Stateless."""

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _minmax_normalize_core(X)


class VectorNormalizeTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible vector (L2) normalisation.  Stateless."""

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _vector_normalize_core(X)


class AreaNormalizeTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible area normalisation.  Stateless."""

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _area_normalize_core(X)


class MeanCenterTransformer(BaseEstimator, TransformerMixin):
    """Mean-center variables using statistics learned during fit."""

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        self.mean_ = np.nanmean(np.asarray(X, dtype=float), axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "mean_"):
            raise RuntimeError("MeanCenterTransformer has not been fitted")
        return np.asarray(X, dtype=float) - self.mean_


class AutoScaleTransformer(BaseEstimator, TransformerMixin):
    """Center and scale variables using training-set statistics."""

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        X = np.asarray(X, dtype=float)
        self.mean_ = np.nanmean(X, axis=0)
        self.scale_ = np.nanstd(X, axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "mean_") or not hasattr(self, "scale_"):
            raise RuntimeError("AutoScaleTransformer has not been fitted")
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_


class DetrendTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible detrending.

    Parameters
    ----------
    order : int, default 1
        Polynomial order (1 = linear, 2 = quadratic).
    """

    def __init__(self, order: int = 1):
        self.order = order

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _detrend_core(X, order=self.order)

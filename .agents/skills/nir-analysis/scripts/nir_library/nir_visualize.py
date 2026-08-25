"""
nir_visualize.py — Full Visualization Suite for NIR Spectroscopy Analysis.

Provides 14+ plotting functions across 6 categories:
  1. Raw/Preprocessed Spectra
  2. Regression Diagnostics
  3. Classification Evaluation
  4. Model Interpretation
  5. Training Process (DL)
  6. Preprocessing Comparison

A unified ``visualize()`` dispatcher lets users call any plot type with a
single entry point.

Dependencies
------------
- **Required**: ``numpy``, ``matplotlib`` (>= 3.5)
- **Optional**: ``seaborn`` (used for heatmap in confusion matrix if available)

All functions accept a ``save_path`` parameter to write figures to disk and
``**kwargs`` for matplotlib-level customisation.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

# ── Optional seaborn ──────────────────────────────────────────────────────────
try:
    import seaborn as sns

    _HAS_SEABORN = True
except ImportError:
    _HAS_SEABORN = False

# ═══════════════════════════════════════════════════════════════════════════════
# Helper utilities
# ═══════════════════════════════════════════════════════════════════════════════

_DEFAULT_FIGSIZE = (5.2, 3.1)
_DEFAULT_DPI = 300
_DEFAULT_COLORMAP = "viridis"
_DEFAULT_STYLE = "seaborn-v0_8-whitegrid"

# ── Chinese font candidates (in order of preference) ────────────────
_CHINESE_FONTS = [
    "SimHei", "Microsoft YaHei", "Noto Sans SC", "DengXian",
    "STXihei", "Microsoft JhengHei", "FangSong", "KaiTi",
]

# ── Wavenumber range for auto-detection (typical NIR: 3500-13000 cm⁻¹) ─
_WAVENUMBER_RANGE = (3500, 13000)


def _find_chinese_font() -> Optional[str]:
    """Return the first available Chinese font, or *None* if none found."""
    import matplotlib.font_manager as fm

    available = {f.name for f in fm.fontManager.ttflist}
    for candidate in _CHINESE_FONTS:
        if candidate in available:
            return candidate
    return None


def _detect_xunit(wavelengths: Optional[np.ndarray]) -> str:
    """Auto-detect whether *wavelengths* are wavenumber or wavelength data.

    Returns ``'wavenumber'``, ``'wavelength'``, or ``'wavelength'``
    if *wavelengths* is ``None``.
    """
    if wavelengths is None:
        return "wavelength"
    # 1) Explicitly descending → wavenumber
    if wavelengths[0] > wavelengths[-1]:
        return "wavenumber"
    # 2) Typical NIR wavenumber range 3500-13000 cm⁻¹
    wl_min, wl_max = float(wavelengths.min()), float(wavelengths.max())
    if _WAVENUMBER_RANGE[0] <= wl_min and wl_max <= _WAVENUMBER_RANGE[1]:
        return "wavenumber"
    return "wavelength"


def _configure_style(style: Optional[str] = None) -> None:
    """Apply a matplotlib style, falling back gracefully.

    Preserves user-set font settings (e.g. from :func:`set_plot_font`)
    which would otherwise be overwritten by ``plt.style.use()``.

    Parameters
    ----------
    style : str, optional
        Style name (e.g. ``'seaborn-v0_8-whitegrid'``).  If the style is not
        available, a warning is emitted and the current style is kept.
    """
    if style is None:
        style = _DEFAULT_STYLE

    # Preserve font settings before applying style
    saved = {
        "font.sans-serif": plt.rcParams.get("font.sans-serif"),
        "font.size": plt.rcParams.get("font.size"),
        "axes.unicode_minus": plt.rcParams.get("axes.unicode_minus"),
        "axes.titlesize": plt.rcParams.get("axes.titlesize"),
        "axes.labelsize": plt.rcParams.get("axes.labelsize"),
        "xtick.labelsize": plt.rcParams.get("xtick.labelsize"),
        "ytick.labelsize": plt.rcParams.get("ytick.labelsize"),
    }

    available = plt.style.available
    if style in available:
        plt.style.use(style)
    else:
        for candidate in available:
            if candidate.startswith(style.split("-v")[0].split("_v")[0]):
                plt.style.use(candidate)
                # Restore font settings (matched a fallback style)
                for k, v in saved.items():
                    if v is not None:
                        plt.rcParams[k] = v
                return
        warnings.warn(f"Style '{style}' not available; using default.")

    # Restore font settings after style is applied
    for k, v in saved.items():
        if v is not None:
            plt.rcParams[k] = v


def _save_or_show(fig: plt.Figure, save_path: Optional[str] = None, **kwargs) -> None:
    """Save figure to disk or display it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to handle.
    save_path : str, optional
        If provided, the figure is saved to this path and then closed.
        Otherwise the figure is shown and NOT closed (caller's responsibility).
    kwargs
        Forwarded to ``fig.savefig()`` (e.g. ``dpi=200``, ``bbox_inches='tight'``).
    """
    if save_path is not None:
        fig.savefig(save_path, **kwargs)
        plt.close(fig)
    # if no save_path, caller keeps control of the figure


def _ensure_2d(
    spectra: np.ndarray,
) -> np.ndarray:
    """Ensure *spectra* is 2-D ``(n_spectra, n_wavelengths)``.

    A single 1-D spectrum is reshaped to ``(1, n)``.
    """
    if spectra.ndim == 1:
        return spectra.reshape(1, -1)
    if spectra.ndim != 2:
        raise ValueError(
            f"Expected 1-D or 2-D array, got shape {spectra.shape}"
        )
    return spectra


# ═══════════════════════════════════════════════════════════════════════════════
# Font & style configuration
# ═══════════════════════════════════════════════════════════════════════════════


def set_plot_font(
    family: Optional[str] = None,
    size: Optional[int] = None,
    title_size: Optional[int] = None,
    label_size: Optional[int] = None,
    tick_size: Optional[int] = None,
) -> None:
    """Configure matplotlib font settings for NIR spectral plots.

    Call this ONCE before any plotting function to apply consistent
    typography.  All parameters are optional — only provided values
    are updated.

    Parameters
    ----------
    family : str, optional
        Font family name.  Use ``'auto'`` to automatically find an
        installed Chinese font (SimHei, Microsoft YaHei, Noto Sans SC,
        etc.).  For Chinese text on Windows, ``'SimHei'`` (黑体) or
        ``'Microsoft YaHei'`` (微软雅黑) are good choices.
    size : int, optional
        Base font size (applies to all text if individual sizes
        are not set).  Default is 10 in matplotlib.
    title_size : int, optional
        Title font size.
    label_size : int, optional
        Axis label font size.
    tick_size : int, optional
        Tick label font size (applies to both x and y axes).

    Examples
    --------
    >>> from nir_visualize import set_plot_font, plot_spectra
    >>> # Auto-detect Chinese font + set sizes
    >>> set_plot_font(family='auto', size=12,
    ...               title_size=16, label_size=14, tick_size=12)
    >>> plot_spectra(X, title='原始光谱')   # Chinese text renders correctly
    """
    if family is not None:
        if family == "auto":
            family = _find_chinese_font() or "DejaVu Sans"
        plt.rcParams["font.sans-serif"] = [family, "DejaVu Sans", "Arial"]
        plt.rcParams["axes.unicode_minus"] = False
    if size is not None:
        plt.rcParams["font.size"] = size
    if title_size is not None:
        plt.rcParams["axes.titlesize"] = title_size
    if label_size is not None:
        plt.rcParams["axes.labelsize"] = label_size
    if tick_size is not None:
        plt.rcParams["xtick.labelsize"] = tick_size
        plt.rcParams["ytick.labelsize"] = tick_size


# ═══════════════════════════════════════════════════════════════════════════════
# ①  Raw / Preprocessed Spectra
# ═══════════════════════════════════════════════════════════════════════════════


def plot_spectra(
    spectra: np.ndarray,
    wavelengths: Optional[np.ndarray] = None,
    title: str = "Spectra",
    xlabel: str = "Wavelength (nm)",
    ylabel: str = "Absorbance (AU)",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    colormap: str = _DEFAULT_COLORMAP,
    style: Optional[str] = _DEFAULT_STYLE,
    alpha: float = 0.8,
    linewidth: float = 0.6,
    legend: bool = True,
    xunit: str = "auto",
    use_seaborn: bool = False,
    **kwargs,
) -> plt.Figure:
    """Overlay multiple spectra on the same axes.

    Parameters
    ----------
    spectra : np.ndarray
        2-D array ``(n_spectra, n_wavelengths)`` or 1-D array (single spectrum).
    wavelengths : np.ndarray, optional
        1-D array of wavelength values.  Defaults to integer indices.
    title : str
        Plot title.
    xlabel, ylabel : str
        Axis labels.
    save_path : str, optional
        If given, save figure to this path.
    figsize : tuple
        Figure dimensions ``(width, height)`` in inches.
    dpi : int
        Figure resolution.
    colormap : str
        Matplotlib colormap name used to colour individual spectra.
    style : str, optional
        Matplotlib style sheet name.
    alpha : float
        Transparency of each line.
    linewidth : float
        Width of each line.
    legend : bool
        Whether to show a legend (auto-generated row numbers).
    **kwargs
        Additional keyword arguments passed to ``ax.plot()``.

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)
    spectra = _ensure_2d(spectra)
    if xunit not in ("auto", "wavelength", "wavenumber"):
        raise ValueError(f"xunit must be 'auto', 'wavelength' or 'wavenumber', got {xunit!r}")
    if xunit == "auto":
        xunit = _detect_xunit(wavelengths)
    if use_seaborn:
        try:
            import seaborn as sns
            sns.set_style("whitegrid")
        except ImportError:
            warnings.warn("seaborn not installed. Install with: pip install seaborn")
    n_spectra, n_wl = spectra.shape

    if wavelengths is None:
        wavelengths = np.arange(n_wl)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    cmap = plt.get_cmap(colormap)
    colors = [cmap(i / max(n_spectra - 1, 1)) for i in range(n_spectra)]

    for i in range(n_spectra):
        ax.plot(
            wavelengths,
            spectra[i],
            color=colors[i],
            alpha=alpha,
            linewidth=linewidth,
            label=f"{i + 1}" if legend else None,
            **kwargs,
        )

    ax.set_title(title, fontsize=10)
    if xunit == "wavenumber":
        ax.invert_xaxis()
        ax.set_xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=8)
    else:
        ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=8)
    if legend and n_spectra <= 50:
        ax.legend(fontsize=6, loc="best", ncol=2)
    fig.tight_layout(pad=0.3)

    _save_or_show(fig, save_path, dpi=dpi)
    return fig


def plot_spectra_comparison(
    before: np.ndarray,
    after: np.ndarray,
    wavelengths: Optional[np.ndarray] = None,
    title: str = "Before vs After",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    colormap: str = _DEFAULT_COLORMAP,
    style: Optional[str] = _DEFAULT_STYLE,
    alpha: float = 0.7,
    linewidth: float = 0.8,
    xunit: str = "auto",
    use_seaborn: bool = False,
    **kwargs,
) -> plt.Figure:
    """Side-by-side comparison of spectra before and after preprocessing.

    Creates two subplots (before / after) sharing the y-axis range so the
    effect of preprocessing is visually apparent.

    Parameters
    ----------
    before : np.ndarray
        2-D or 1-D spectra before preprocessing.
    after : np.ndarray
        Corresponding spectra after preprocessing.
    wavelengths : np.ndarray, optional
        1-D wavelength array.
    title : str
        Overall figure title.
    save_path : str, optional
    figsize, dpi, colormap, style, alpha, linewidth
        Forwarded to matplotlib.
    **kwargs
        Additional ``ax.plot()`` arguments.

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)
    if xunit not in ("auto", "wavelength", "wavenumber"):
        raise ValueError(f"xunit must be 'auto', 'wavelength' or 'wavenumber', got {xunit!r}")
    if xunit == "auto":
        xunit = _detect_xunit(wavelengths)
    if use_seaborn:
        try:
            import seaborn as sns
            sns.set_style("whitegrid")
        except ImportError:
            warnings.warn("seaborn not installed. Install with: pip install seaborn")
    before = _ensure_2d(before)
    after = _ensure_2d(after)

    if before.shape != after.shape:
        raise ValueError(
            f"before shape {before.shape} != after shape {after.shape}"
        )

    n_spectra, n_wl = before.shape
    if wavelengths is None:
        wavelengths = np.arange(n_wl)

    cmap = plt.get_cmap(colormap)
    colors = [cmap(i / max(n_spectra - 1, 1)) for i in range(n_spectra)]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(figsize[0] * 1.8, figsize[1]), dpi=dpi, sharey=True)

    for i in range(n_spectra):
        ax0.plot(wavelengths, before[i], color=colors[i], alpha=alpha, linewidth=linewidth, **kwargs)
        ax1.plot(wavelengths, after[i], color=colors[i], alpha=alpha, linewidth=linewidth, **kwargs)

    ax0.set_title("Before", fontsize=9)
    ax0.set_xlabel("Wavelength (nm)", fontsize=8)
    ax0.set_ylabel("Absorbance (AU)", fontsize=8)
    ax0.tick_params(labelsize=7)

    ax1.set_title("After", fontsize=9)
    ax1.set_xlabel("Wavelength (nm)", fontsize=8)
    ax1.tick_params(labelsize=7)

    if xunit == "wavenumber":
        ax0.invert_xaxis()
        ax1.invert_xaxis()
        ax0.set_xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=8)
        ax1.set_xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=8)

    fig.tight_layout(pad=0.3)
    _save_or_show(fig, save_path, dpi=dpi)
    return fig


def plot_spectra_grid(
    spectra_list: List[np.ndarray],
    titles: Optional[List[str]] = None,
    wavelengths: Optional[np.ndarray] = None,
    ncols: int = 3,
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    colormap: str = _DEFAULT_COLORMAP,
    style: Optional[str] = _DEFAULT_STYLE,
    xunit: str = "auto",
    use_seaborn: bool = False,
    **kwargs,
) -> plt.Figure:
    """Grid of subplots showing multiple spectra / preprocessing methods.

    Parameters
    ----------
    spectra_list : list of np.ndarray
        Each entry is a 2-D ``(n_spectra, n_wavelengths)`` or 1-D array to
        plot in its own subplot.
    titles : list of str, optional
        Title for each subplot.  If ``None``, auto-names are used.
    wavelengths : np.ndarray, optional
        1-D wavelength array (shared across subplots).
    ncols : int
        Number of columns in the grid.
    save_path : str, optional
    figsize, dpi, colormap, style
        Matplotlib configuration.
    xunit : str
        ``'wavelength'`` (default) or ``'wavenumber'``.
    use_seaborn : bool
        Apply seaborn ``whitegrid`` style if ``True``.
    **kwargs
        Additional ``ax.plot()`` arguments.
    """
    import warnings as _w
    _configure_style(style)
    if xunit not in ("auto", "wavelength", "wavenumber"):
        raise ValueError(f"xunit must be 'auto', 'wavelength' or 'wavenumber', got {xunit!r}")
    if xunit == "auto":
        xunit = _detect_xunit(wavelengths)
    if use_seaborn:
        try:
            import seaborn as sns
            sns.set_style("whitegrid")
        except ImportError:
            _w.warn("seaborn not installed. Install with: pip install seaborn")

    n_plots = len(spectra_list)
    nrows = int(np.ceil(n_plots / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize[0] * 0.9 * ncols, figsize[1] * 0.8 * nrows), dpi=dpi, squeeze=False)

    for idx in range(n_plots):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        data = _ensure_2d(spectra_list[idx])
        n_spec, n_wl = data.shape
        wl = wavelengths if wavelengths is not None else np.arange(n_wl)

        cmap = plt.get_cmap(colormap)
        n_colors = data.shape[0]
        colors = [cmap(i / max(n_colors - 1, 1)) for i in range(n_colors)]

        for i in range(n_spec):
            ax.plot(wl, data[i], color=colors[i], linewidth=0.8, alpha=0.7, **kwargs)

        label = titles[idx] if titles and idx < len(titles) else f"Set {idx + 1}"
        ax.set_title(label, fontsize=9)
        ax.tick_params(labelsize=7)

        if xunit == "wavenumber":
            ax.invert_xaxis()

    # Hide unused subplots
    for idx in range(n_plots, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig.tight_layout(pad=0.3)
    _save_or_show(fig, save_path, dpi=dpi)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# ②  Regression Diagnostics
# ═══════════════════════════════════════════════════════════════════════════════


def plot_predicted_vs_reference(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: Optional[Dict[str, float]] = None,
    title: str = "Predicted vs Reference",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    colormap: str = _DEFAULT_COLORMAP,
    style: Optional[str] = _DEFAULT_STYLE,
    **kwargs,
) -> plt.Figure:
    """Scatter plot of predicted vs reference values with identity line.

    An R^2 annotation is automatically computed and shown in the legend box.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth reference values.
    y_pred : np.ndarray
        Model predictions.
    metrics : dict, optional
        Additional metrics to annotate (e.g. ``{'RMSE': 0.34}``).
    title : str
    save_path : str, optional
    figsize, dpi, colormap, style
    **kwargs
        Additional ``ax.scatter()`` arguments.

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # Scatter
    ax.scatter(y_true, y_pred, alpha=0.6, edgecolors="k", linewidths=0.5, **kwargs)

    # Identity line
    val_min = min(y_true.min(), y_pred.min())
    val_max = max(y_true.max(), y_pred.max())
    margin = (val_max - val_min) * 0.05
    ax.plot(
        [val_min - margin, val_max + margin],
        [val_min - margin, val_max + margin],
        "k--",
        linewidth=1,
        label="Identity (y=x)",
    )

    # Annotation box
    ann_parts = [rf"$R^2 = {r2:.4f}$"]
    if metrics:
        for k, v in metrics.items():
            ann_parts.append(f"{k} = {v:.4f}" if isinstance(v, float) else f"{k} = {v}")
    ann_text = "\n".join(ann_parts)
    ax.text(
        0.05,
        0.95,
        ann_text,
        transform=ax.transAxes,
        fontsize=7,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8),
    )

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Reference", fontsize=8)
    ax.set_ylabel("Predicted", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_aspect("equal")
    fig.tight_layout(pad=0.3)

    _save_or_show(fig, save_path, dpi=dpi)
    return fig


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Residuals",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    colormap: str = _DEFAULT_COLORMAP,
    style: Optional[str] = _DEFAULT_STYLE,
    **kwargs,
) -> plt.Figure:
    """Residuals vs predicted values plot with zero reference line.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth reference values.
    y_pred : np.ndarray
        Model predictions.
    title : str
    save_path : str, optional
    figsize, dpi, colormap, style
    **kwargs
        Additional ``ax.scatter()`` arguments.

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    residuals = y_true - y_pred

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    ax.scatter(y_pred, residuals, alpha=0.6, edgecolors="k", linewidths=0.5, **kwargs)
    ax.axhline(y=0, color="r", linestyle="--", linewidth=1, label="Zero error")

    # Optional: running statistics
    mean_res = np.mean(residuals)
    std_res = np.std(residuals)
    ax.text(
        0.05,
        0.95,
        f"Mean residual = {mean_res:.4f}\nStd residual = {std_res:.4f}",
        transform=ax.transAxes,
        fontsize=7,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
    )

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("Residual (true - predicted)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout(pad=0.3)

    _save_or_show(fig, save_path, dpi=dpi)
    return fig


def plot_rmse_vs_components(
    rmse_by_component: Union[np.ndarray, List[float], Dict[int, float]],
    n_components: Optional[int] = None,
    title: str = "RMSE vs Components",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    colormap: str = _DEFAULT_COLORMAP,
    style: Optional[str] = _DEFAULT_STYLE,
    **kwargs,
) -> plt.Figure:
    """Line plot of RMSE against number of model components (e.g. PLS LVs).

    Useful for selecting the optimal number of latent variables / components.

    Parameters
    ----------
    rmse_by_component : array-like or dict
        RMSE values indexed by component number.  If a dict, keys are component
        counts and values are RMSEs.  Otherwise treated as sequential starting
        from 1.
    n_components : int, optional
        The selected number of components (highlighted with a marker).
        If not provided, the minimiser is highlighted.
    title : str
    save_path : str, optional
    figsize, dpi, colormap, style
    **kwargs
        Additional ``ax.plot()`` arguments.

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)

    if isinstance(rmse_by_component, dict):
        components = np.array(list(rmse_by_component.keys()))
        rmse_vals = np.array(list(rmse_by_component.values()))
    else:
        rmse_vals = np.asarray(rmse_by_component).ravel()
        components = np.arange(1, len(rmse_vals) + 1)

    if n_components is None:
        n_components = int(components[np.argmin(rmse_vals)])

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    ax.plot(components, rmse_vals, "o-", linewidth=2, markersize=6, **kwargs)

    # Highlight selected component
    idx_selected = int(np.where(components == n_components)[0][0])
    ax.plot(
        n_components,
        rmse_vals[idx_selected],
        "ro",
        markersize=10,
        label=f"Selected: {n_components} components\nRMSE = {rmse_vals[idx_selected]:.4f}",
    )

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Number of Components", fontsize=8)
    ax.set_ylabel("RMSE", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout(pad=0.3)

    _save_or_show(fig, save_path, dpi=dpi)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# ③  Classification Evaluation
# ═══════════════════════════════════════════════════════════════════════════════


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    colormap: str = "Blues",
    style: Optional[str] = _DEFAULT_STYLE,
    annotate: bool = True,
    **kwargs,
) -> plt.Figure:
    """Confusion matrix heatmap.

    Uses seaborn heatmap if available, otherwise falls back to matplotlib
    ``imshow``.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth class labels (integer-encoded).
    y_pred : np.ndarray
        Predicted class labels (integer-encoded).
    labels : list of str, optional
        Class names for axis ticks.
    title : str
    save_path : str, optional
    figsize, dpi, colormap, style
    annotate : bool
        Whether to annotate cells with counts.
    **kwargs
        Additional arguments (forwarded to ``sns.heatmap`` or ``ax.imshow``).

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    # Build confusion matrix
    unique = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(unique)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        i = int(np.where(unique == t)[0][0])
        j = int(np.where(unique == p)[0][0])
        cm[i, j] += 1

    if labels is None:
        labels = [str(u) for u in unique]

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    if _HAS_SEABORN:
        sns.heatmap(
            cm,
            annot=annotate,
            fmt="d",
            cmap=colormap,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            cbar_kws={"label": "Count"},
            **kwargs,
        )
    else:
        im = ax.imshow(cm, interpolation="nearest", cmap=colormap, **kwargs)
        ax.figure.colorbar(im, ax=ax, label="Count")
        ax.set_xticks(np.arange(n_classes))
        ax.set_yticks(np.arange(n_classes))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        if annotate:
            for i in range(n_classes):
                for j in range(n_classes):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black")

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Predicted label", fontsize=8)
    ax.set_ylabel("True label", fontsize=8)
    fig.tight_layout(pad=0.3)

    _save_or_show(fig, save_path, dpi=dpi)
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    title: str = "ROC Curve",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    colormap: str = _DEFAULT_COLORMAP,
    style: Optional[str] = _DEFAULT_STYLE,
    **kwargs,
) -> plt.Figure:
    """ROC curve(s) with AUC annotation.

    Supports both binary and multi-class classification.  For multi-class,
    one-vs-rest ROC curves are plotted for each class.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth labels (integer-encoded).
    y_pred_proba : np.ndarray
        Predicted probabilities.  Shape ``(n_samples,)`` for binary or
        ``(n_samples, n_classes)`` for multi-class.
    title : str
    save_path : str, optional
    figsize, dpi, colormap, style
    **kwargs
        Additional ``ax.plot()`` arguments.

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)
    y_true = np.asarray(y_true).ravel()
    y_pred_proba = np.asarray(y_pred_proba)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    if y_pred_proba.ndim == 1 or y_pred_proba.shape[1] == 1:
        # Binary
        if y_pred_proba.ndim == 2:
            y_pred_proba = y_pred_proba[:, 1] if y_pred_proba.shape[1] >= 2 else y_pred_proba.ravel()
        fpr, tpr, _ = _roc_curve(y_true, y_pred_proba)
        auc_val = _auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2, label=f"ROC (AUC = {auc_val:.4f})", **kwargs)
    else:
        # Multi-class: one-vs-rest
        n_classes = y_pred_proba.shape[1]
        cmap = plt.get_cmap(colormap)
        for c in range(n_classes):
            y_bin = (y_true == c).astype(float)
            fpr, tpr, _ = _roc_curve(y_bin, y_pred_proba[:, c])
            auc_val = _auc(fpr, tpr)
            ax.plot(
                fpr, tpr, linewidth=1.5,
                color=cmap(c / max(n_classes - 1, 1)),
                label=f"Class {c} (AUC = {auc_val:.4f})",
                **kwargs,
            )

    # Diagonal reference
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("False Positive Rate", fontsize=8)
    ax.set_ylabel("True Positive Rate", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    fig.tight_layout(pad=0.3)

    _save_or_show(fig, save_path, dpi=dpi)
    return fig


# Internal ROC helpers (avoiding sklearn dependency)
def _roc_curve(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ROC curve points without sklearn."""
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()

    # Sort by score descending
    desc_inds = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[desc_inds]
    y_score_sorted = y_score[desc_inds]

    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)

    n_pos = tps[-1] if len(tps) > 0 else 1
    n_neg = fps[-1] if len(fps) > 0 else 1

    tpr = np.insert(tps / max(n_pos, 1), 0, 0.0)
    fpr = np.insert(fps / max(n_neg, 1), 0, 0.0)

    return fpr, tpr, y_score_sorted


def _auc(x: np.ndarray, y: np.ndarray) -> float:
    """Compute area under curve via trapezoidal rule."""
    if len(x) < 2:
        return 0.5
    # Sort by x
    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]
    # numpy >= 2.0 renamed trapz -> trapezoid
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    if _trapz is None:
        raise RuntimeError("NumPy missing both trapz and trapezoid")
    return float(_trapz(y_sorted, x_sorted))


def plot_pca_scores(
    X: np.ndarray,
    labels: Optional[np.ndarray] = None,
    n_components: int = 2,
    title: str = "PCA Scores",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    colormap: str = _DEFAULT_COLORMAP,
    style: Optional[str] = _DEFAULT_STYLE,
    **kwargs,
) -> plt.Figure:
    """2-D or 3-D PCA score plot colored by class labels.

    PCA is computed internally via ``np.linalg.svd`` (no sklearn dependency).

    Parameters
    ----------
    X : np.ndarray
        2-D data matrix ``(n_samples, n_features)``.
    labels : np.ndarray, optional
        Class labels for colour coding.  Shape ``(n_samples,)``.
    n_components : int
        Number of PCs to plot (2 or 3).
    title : str
    save_path : str, optional
    figsize, dpi, colormap, style
    **kwargs
        Additional ``ax.scatter()`` or ``scatter3D()`` arguments.

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)
    X = np.asarray(X)
    n_samples = X.shape[0]

    # Mean-center and SVD
    X_centered = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    scores = U[:, :n_components] * S[:n_components]

    # Compute explained variance
    total_var = np.sum(S ** 2)
    exp_var = (S[:n_components] ** 2) / total_var if total_var > 0 else np.zeros(n_components)

    if labels is not None:
        labels = np.asarray(labels).ravel()
        unique_labels = np.unique(labels)
        n_unique = len(unique_labels)
    else:
        unique_labels = np.array([0])
        n_unique = 1

    cmap = plt.get_cmap(colormap)
    colors = [cmap(i / max(n_unique - 1, 1)) for i in range(n_unique)]

    if n_components == 3:
        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
        for i, ul in enumerate(unique_labels):
            mask = labels == ul if labels is not None else slice(None)
            ax.scatter(
                scores[mask, 0], scores[mask, 1], scores[mask, 2],
                color=colors[i], label=str(ul), alpha=0.7, edgecolors="k", linewidths=0.3,
                **kwargs,
            )
        ax.set_xlabel(f"PC1 ({exp_var[0]:.1%})", fontsize=8)
        ax.set_ylabel(f"PC2 ({exp_var[1]:.1%})", fontsize=8)
        ax.set_zlabel(f"PC3 ({exp_var[2]:.1%})", fontsize=8)  # type: ignore[arg-type]
        if n_unique > 1:
            ax.legend(fontsize=7)
    else:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        for i, ul in enumerate(unique_labels):
            mask = labels == ul if labels is not None else slice(None)
            ax.scatter(
                scores[mask, 0], scores[mask, 1],
                color=colors[i], label=str(ul), alpha=0.7, edgecolors="k", linewidths=0.3,
                **kwargs,
            )
        ax.set_xlabel(f"PC1 ({exp_var[0]:.1%})", fontsize=8)
        ax.set_ylabel(f"PC2 ({exp_var[1]:.1%})", fontsize=8)
        if n_unique > 1:
            ax.legend(fontsize=7)

    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=8)
    fig.tight_layout(pad=0.3)

    _save_or_show(fig, save_path, dpi=dpi)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# ④  Model Interpretation
# ═══════════════════════════════════════════════════════════════════════════════


def plot_shap_summary(
    shap_values: np.ndarray,
    X: np.ndarray,
    feature_names: Optional[List[str]] = None,
    max_display: int = 20,
    title: str = "SHAP Summary",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (12, 8),
    dpi: int = _DEFAULT_DPI,
    colormap: str = "RdBu_r",
    style: Optional[str] = _DEFAULT_STYLE,
    **kwargs,
) -> plt.Figure:
    """SHAP beeswarm / summary plot (pure matplotlib implementation).

    For each feature, a vertical strip of points shows the distribution of
    SHAP values.  Points are coloured by the feature value (red = high,
    blue = low).

    Parameters
    ----------
    shap_values : np.ndarray
        SHAP values, shape ``(n_samples, n_features)``.
    X : np.ndarray
        Feature matrix used for colour coding.
    feature_names : list of str, optional
        Feature names.  Defaults to ``"Feature 0"``, ``"Feature 1"``, …
    max_display : int
        Maximum number of features to show (most important first, by mean
        absolute SHAP value).
    title : str
    save_path : str, optional
    figsize, dpi, colormap, style
    **kwargs
        Additional ``ax.scatter()`` arguments.

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)
    shap_values = np.asarray(shap_values)
    X = np.asarray(X)

    n_features = shap_values.shape[1]
    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(n_features)]

    # Sort features by mean |SHAP|
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    sorted_idx = np.argsort(mean_abs)[::-1]

    # Limit display
    n_display = min(max_display, n_features)
    display_idx = sorted_idx[:n_display]
    display_names = [feature_names[i] for i in display_idx]

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    cmap = plt.get_cmap(colormap)

    # Normalise X values for colour mapping (global min/max per feature)
    for rank, feat_idx in enumerate(display_idx):
        sv = shap_values[:, feat_idx]
        xv = X[:, feat_idx]

        # Jitter for beeswarm effect (vertical)
        jitter = np.random.RandomState(42).uniform(-0.3, 0.3, size=len(sv))

        # Colour by feature value
        vmin, vmax = xv.min(), xv.max()
        norm_x = (xv - vmin) / (vmax - vmin + 1e-12)
        colors = cmap(norm_x)

        y_pos = rank + jitter
        ax.scatter(sv, y_pos, c=colors, alpha=0.5, s=8, edgecolors="none", **kwargs)

        # Vertical line at zero
        ax.axvline(0, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)

    ax.set_yticks(np.arange(n_display))
    ax.set_yticklabels(display_names, fontsize=7)
    ax.set_xlabel("SHAP value (impact on model output)", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=7)
    ax.set_ylim(-1, n_display)
    fig.tight_layout(pad=0.3)

    _save_or_show(fig, save_path, dpi=dpi)
    return fig


def plot_shap_bar(
    shap_values: np.ndarray,
    feature_names: Optional[List[str]] = None,
    max_display: int = 20,
    title: str = "SHAP Feature Importance",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 8),
    dpi: int = _DEFAULT_DPI,
    colormap: str = _DEFAULT_COLORMAP,
    style: Optional[str] = _DEFAULT_STYLE,
    **kwargs,
) -> plt.Figure:
    """SHAP bar plot — mean absolute SHAP value per feature.

    Parameters
    ----------
    shap_values : np.ndarray
        SHAP values, shape ``(n_samples, n_features)``.
    feature_names : list of str, optional
    max_display : int
        Maximum number of features to show.
    title : str
    save_path, figsize, dpi, colormap, style
    **kwargs
        Additional ``ax.barh()`` arguments.

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)
    shap_values = np.asarray(shap_values)
    n_features = shap_values.shape[1]

    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(n_features)]

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    sorted_idx = np.argsort(mean_abs)[::-1]

    n_display = min(max_display, n_features)
    display_idx = sorted_idx[:n_display]
    display_names = [feature_names[i] for i in display_idx][::-1]  # ascending for barh
    display_vals = mean_abs[display_idx][::-1]

    cmap = plt.get_cmap(colormap)
    colors = [cmap(i / max(n_display - 1, 1)) for i in range(n_display)]

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.barh(range(n_display), display_vals, color=colors, **kwargs)
    ax.set_yticks(range(n_display))
    ax.set_yticklabels(display_names, fontsize=7)
    ax.set_xlabel("Mean |SHAP|", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=7)
    fig.tight_layout(pad=0.3)

    _save_or_show(fig, save_path, dpi=dpi)
    return fig


def plot_vip_scores(
    vip_scores: np.ndarray,
    wavelengths: Optional[np.ndarray] = None,
    threshold: float = 1.0,
    title: str = "VIP Scores",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    colormap: str = _DEFAULT_COLORMAP,
    style: Optional[str] = _DEFAULT_STYLE,
    xunit: str = "auto",
    **kwargs,
) -> plt.Figure:
    """VIP (Variable Importance in Projection) score plot.

    A bar/line chart showing VIP scores for each wavelength with a threshold
    line at the specified value (default 1.0).

    Parameters
    ----------
    vip_scores : np.ndarray
        1-D array of VIP scores, length ``n_wavelengths``.
    wavelengths : np.ndarray, optional
        1-D wavelength array.  Defaults to integer indices.
    threshold : float
        VIP threshold (line + colour coding).  Default 1.0.
    title : str
    save_path : str, optional
    figsize, dpi, colormap, style
    **kwargs
        Additional ``ax.bar()`` or ``ax.fill_between()`` arguments.

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)
    vip_scores = np.asarray(vip_scores).ravel()
    n = len(vip_scores)

    if wavelengths is None:
        wavelengths = np.arange(n)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # Colour bars by threshold
    colors = np.where(vip_scores >= threshold, "#2ca02c", "#d62728")

    ax.bar(wavelengths, vip_scores, width=min(1, (wavelengths[-1] - wavelengths[0]) / n * 0.8),
           color=colors, alpha=0.7, **kwargs)

    # Threshold line
    ax.axhline(y=threshold, color="blue", linestyle="--", linewidth=1.5,
               label=f"Threshold = {threshold}")

    # Shade above-threshold region
    ax.fill_between(wavelengths, threshold, vip_scores.max() * 1.1,
                    where=(vip_scores >= threshold), color="green", alpha=0.08)

    ax.set_title(title, fontsize=10)
    if xunit not in ("auto", "wavelength", "wavenumber"):
        raise ValueError("xunit must be 'auto', 'wavelength' or 'wavenumber'")
    detected_xunit = _detect_xunit(np.asarray(wavelengths)) if xunit == "auto" else xunit
    ax.set_xlabel(
        "Wavenumber (cm$^{-1}$)" if detected_xunit == "wavenumber" else "Wavelength (nm)",
        fontsize=8,
    )
    ax.set_ylabel("VIP Score", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7)

    # Count above threshold
    n_above = int(np.sum(vip_scores >= threshold))
    ax.text(
        0.98, 0.95, f"Features > {threshold}: {n_above}/{n}",
        transform=ax.transAxes, fontsize=7,
        verticalalignment="top", horizontalalignment="right",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )

    fig.tight_layout(pad=0.3)
    _save_or_show(fig, save_path, dpi=dpi)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# ⑤  Training Process (DL)
# ═══════════════════════════════════════════════════════════════════════════════


def plot_training_history(
    history: Dict[str, List[float]],
    title: str = "Training History",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    colormap: str = _DEFAULT_COLORMAP,
    style: Optional[str] = _DEFAULT_STYLE,
    **kwargs,
) -> plt.Figure:
    """Plot training and validation loss / metrics over epochs.

    Parameters
    ----------
    history : dict of str → list of float
        Expected keys (all optional): ``'train_loss'``, ``'val_loss'``,
        ``'train_metric'``, ``'val_metric'``.  Lists must be the same length
        (number of epochs).
    title : str
    save_path : str, optional
    figsize, dpi, colormap, style
    **kwargs
        Additional ``ax.plot()`` arguments.

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)

    # Determine how many subplots we need
    has_loss = "train_loss" in history or "val_loss" in history
    has_metric = "train_metric" in history or "val_metric" in history
    n_plots = has_loss + has_metric

    if n_plots == 0:
        raise ValueError(
            "history must contain at least one of 'train_loss', 'val_loss', "
            "'train_metric', or 'val_metric'"
        )

    fig, axes = plt.subplots(1, n_plots, figsize=(figsize[0] * n_plots, figsize[1]), dpi=dpi, squeeze=False)

    plot_idx = 0

    # Loss subplot
    if has_loss:
        ax = axes[0][plot_idx]
        epochs = np.arange(1, len(history.get("train_loss", history.get("val_loss", []))) + 1)
        if "train_loss" in history:
            ax.plot(epochs, history["train_loss"], "b-", linewidth=2, label="Training loss", **kwargs)
        if "val_loss" in history:
            ax.plot(epochs, history["val_loss"], "r-", linewidth=2, label="Validation loss", **kwargs)
        ax.set_title("Loss", fontsize=9)
        ax.set_xlabel("Epoch", fontsize=8)
        ax.set_ylabel("Loss", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
        # ax.grid(True, alpha=0.3)
        plot_idx += 1

    # Metric subplot
    if has_metric:
        ax = axes[0][plot_idx]
        epochs = np.arange(1, len(history.get("train_metric", history.get("val_metric", []))) + 1)
        if "train_metric" in history:
            ax.plot(epochs, history["train_metric"], "b-", linewidth=2, label="Training metric", **kwargs)
        if "val_metric" in history:
            ax.plot(epochs, history["val_metric"], "r-", linewidth=2, label="Validation metric", **kwargs)
        ax.set_title("Metric", fontsize=9)
        ax.set_xlabel("Epoch", fontsize=8)
        ax.set_ylabel("Metric", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
        # ax.grid(True, alpha=0.3)
        plot_idx += 1

    fig.suptitle(title, fontsize=10, y=1.02)
    fig.tight_layout(pad=0.3)

    _save_or_show(fig, save_path, dpi=dpi)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# ⑥  Preprocessing Comparison
# ═══════════════════════════════════════════════════════════════════════════════


def plot_preprocessing_comparison(
    original: np.ndarray,
    processed_dict: Dict[str, np.ndarray],
    wavelengths: Optional[np.ndarray] = None,
    ncols: int = 3,
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    colormap: str = _DEFAULT_COLORMAP,
    style: Optional[str] = _DEFAULT_STYLE,
    **kwargs,
) -> plt.Figure:
    """Multi-panel grid comparing original spectra against several preprocessing methods.

    The first subplot shows the original spectrum, and subsequent subplots
    each show one preprocessing method's result.

    Parameters
    ----------
    original : np.ndarray
        2-D ``(n_spectra, n_wavelengths)`` or 1-D original spectrum.
    processed_dict : dict of str → np.ndarray
        Mapping from method name to processed spectrum(s) of the same shape as
        *original*.
    wavelengths : np.ndarray, optional
        1-D wavelength array.
    ncols : int
        Number of columns in the grid.
    save_path : str, optional
    figsize, dpi, colormap, style
    **kwargs
        Additional ``ax.plot()`` arguments.

    Returns
    -------
    plt.Figure
    """
    _configure_style(style)
    original = _ensure_2d(original)
    n_wl = original.shape[1]

    if wavelengths is None:
        wavelengths = np.arange(n_wl)

    method_names = list(processed_dict.keys())
    n_methods = len(method_names)
    n_plots = 1 + n_methods
    nrows = int(np.ceil(n_plots / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize[0] * 0.9 * ncols, figsize[1] * 0.8 * nrows),
                              dpi=dpi, squeeze=False)

    cmap = plt.get_cmap(colormap)

    # Helper to plot a spectrum set
    def _plot_on_ax(ax, data, label):
        data = _ensure_2d(data)
        n_spec = data.shape[0]
        colors = [cmap(i / max(n_spec - 1, 1)) for i in range(n_spec)]
        for i in range(n_spec):
            ax.plot(wavelengths, data[i], color=colors[i], linewidth=0.8, alpha=0.7, **kwargs)
        ax.set_title(label, fontsize=8)
        ax.tick_params(labelsize=7)

    # Original
    _plot_on_ax(axes[0][0], original, "Original")

    # Processed methods
    for idx, name in enumerate(method_names):
        row, col = divmod(idx + 1, ncols)
        _plot_on_ax(axes[row][col], processed_dict[name], name)

    # Hide unused subplots
    for idx in range(n_plots, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig.tight_layout(pad=0.3)
    _save_or_show(fig, save_path, dpi=dpi)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Unified API — visualize() dispatcher
# ═══════════════════════════════════════════════════════════════════════════════

_VISUALIZATION_OPTIONS: Dict[str, str] = {
    "spectra": "Overlay multiple raw/preprocessed spectra",
    "spectra_comparison": "Side-by-side before/after preprocessing comparison",
    "spectra_grid": "Grid of subplots showing multiple spectra sets",
    "predicted_vs_reference": "Scatter plot of predicted vs reference with R^2",
    "residuals": "Residuals vs predicted values with zero line",
    "rmse_vs_components": "RMSE vs number of components (LV selection)",
    "confusion_matrix": "Confusion matrix heatmap",
    "roc_curve": "ROC curve with AUC annotation",
    "pca_scores": "2D/3D PCA score plot colored by labels",
    "shap_summary": "SHAP beeswarm summary plot",
    "shap_bar": "SHAP mean absolute value bar plot",
    "vip_scores": "VIP score bar/line plot with threshold",
    "training_history": "Training and validation loss/metrics curves",
    "preprocessing_comparison": "Multi-panel grid comparing preprocessing methods",
}


def get_visualization_options() -> Dict[str, str]:
    """Return a dictionary of available plot types with descriptions.

    Returns
    -------
    dict of str → str
        Keys are ``plot_type`` values for ``visualize()``, values are
        one-line descriptions.
    """
    return dict(_VISUALIZATION_OPTIONS)


def visualize(
    data: Any,
    plot_type: str = "spectra",
    **kwargs,
) -> plt.Figure:
    """Unified dispatcher — generate any plot type through a single entry point.

    Parameters
    ----------
    data : any
        The primary data argument for the underlying plot function.  See the
        individual function signatures for details.
    plot_type : str
        One of the keys returned by :func:`get_visualization_options`.
    **kwargs
        All keyword arguments are forwarded to the underlying plot function.

    Returns
    -------
    plt.Figure

    Raises
    ------
    ValueError
        If *plot_type* is not recognised.
    """
    dispatch: Dict[str, Callable[..., plt.Figure]] = {
        "spectra": plot_spectra,
        "spectra_comparison": plot_spectra_comparison,
        "spectra_grid": plot_spectra_grid,
        "predicted_vs_reference": plot_predicted_vs_reference,
        "residuals": plot_residuals,
        "rmse_vs_components": plot_rmse_vs_components,
        "confusion_matrix": plot_confusion_matrix,
        "roc_curve": plot_roc_curve,
        "pca_scores": plot_pca_scores,
        "shap_summary": plot_shap_summary,
        "shap_bar": plot_shap_bar,
        "vip_scores": plot_vip_scores,
        "training_history": plot_training_history,
        "preprocessing_comparison": plot_preprocessing_comparison,
    }

    if plot_type not in dispatch:
        raise ValueError(
            f"Unknown plot_type '{plot_type}'. "
            f"Available: {list(dispatch.keys())}"
        )

    func = dispatch[plot_type]

    # The first positional argument is plot-specific
    if plot_type == "spectra_comparison":
        # Needs two positional args: before, after
        if isinstance(data, tuple) and len(data) == 2:
            return func(data[0], data[1], **kwargs)
        raise ValueError(
            "For plot_type='spectra_comparison', pass data=(before, after) as a tuple."
        )
    elif plot_type == "spectra_grid":
        return func(data, **kwargs)
    elif plot_type == "preprocessing_comparison":
        # data should be (original, processed_dict)
        if isinstance(data, tuple) and len(data) == 2:
            return func(data[0], data[1], **kwargs)
        raise ValueError(
            "For plot_type='preprocessing_comparison', pass data=(original, processed_dict) as a tuple."
        )
    elif plot_type == "predicted_vs_reference":
        if isinstance(data, tuple) and len(data) == 2:
            return func(data[0], data[1], **kwargs)
        raise ValueError(
            "For plot_type='predicted_vs_reference', pass data=(y_true, y_pred) as a tuple."
        )
    elif plot_type == "residuals":
        if isinstance(data, tuple) and len(data) == 2:
            return func(data[0], data[1], **kwargs)
        raise ValueError(
            "For plot_type='residuals', pass data=(y_true, y_pred) as a tuple."
        )
    elif plot_type == "confusion_matrix":
        if isinstance(data, tuple) and len(data) == 2:
            return func(data[0], data[1], **kwargs)
        raise ValueError(
            "For plot_type='confusion_matrix', pass data=(y_true, y_pred) as a tuple."
        )
    elif plot_type == "roc_curve":
        if isinstance(data, tuple) and len(data) == 2:
            return func(data[0], data[1], **kwargs)
        raise ValueError(
            "For plot_type='roc_curve', pass data=(y_true, y_pred_proba) as a tuple."
        )
    elif plot_type == "pca_scores":
        return func(data, **kwargs)
    elif plot_type == "shap_summary":
        if isinstance(data, tuple) and len(data) == 2:
            return func(data[0], data[1], **kwargs)
        raise ValueError(
            "For plot_type='shap_summary', pass data=(shap_values, X) as a tuple."
        )
    elif plot_type == "shap_bar":
        return func(data, **kwargs)
    elif plot_type == "vip_scores":
        return func(data, **kwargs)
    elif plot_type == "training_history":
        return func(data, **kwargs)
    else:
        # Default: spectra
        return func(data, **kwargs)

"""
nir_core.py — Core data structures and utilities for NIR spectroscopy.

Provides the foundational data contract for all downstream NIR skills:
    - Spectrum: immutable namedtuple (x, y, metadata) for a single spectrum
    - SpectrumCollection: composable, iterable, indexable collection of spectra
    - singledispatch functions operating uniformly on both single and collection

All preprocessing, modeling, and visualization skills build on this module.
"""

from __future__ import annotations

import json
from collections import namedtuple
from functools import singledispatch
from typing import Any, Iterator, List, Optional, Union

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════════
# Spectrum — immutable namedtuple
# ═══════════════════════════════════════════════════════════════════════════════


class Spectrum(namedtuple("Spectrum", ["x", "y", "metadata"])):
    """Immutable representation of a single NIR spectrum.

    Parameters
    ----------
    x : np.ndarray
        Wavelength or axis values (e.g. 800–2500 nm).  Shape ``(n,)``.
    y : np.ndarray
        Intensity / absorbance / reflectance values.  Shape ``(n,)``.
    metadata : dict
        Arbitrary key-value pairs (sample ID, date, treatment, …).

    Notes
    -----
    ``Spectrum`` is a ``namedtuple`` — instances are **immutable**, **hashable**,
    and support tuple unpacking::

        x, y, meta = spectrum

    Because ``__slots__ = ()``, no per-instance ``__dict__`` is created,
    keeping memory usage low.
    """

    __slots__ = ()  # preserve immutability — no instance dict

    # ── serialisation ──────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save this spectrum to a compressed ``.npz`` file.

        Parameters
        ----------
        path : str
            File path (``.npz`` extension recommended).
        """
        np.savez_compressed(
            path,
            x=self.x,
            y=self.y,
            metadata=json.dumps(self.metadata),
        )

    @classmethod
    def load(cls, path: str) -> "Spectrum":
        """Load a spectrum from a ``.npz`` file written by :meth:`save`.

        Parameters
        ----------
        path : str
            Path to the ``.npz`` file.

        Returns
        -------
        Spectrum
        """
        data = np.load(path, allow_pickle=True)
        raw = data["metadata"]
        meta_str = raw.item() if hasattr(raw, "item") else raw
        return cls(
            x=data["x"],
            y=data["y"],
            metadata=json.loads(meta_str),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# SpectrumCollection — composable container
# ═══════════════════════════════════════════════════════════════════════════════


class SpectrumCollection:
    """Ordered, indexable, iterable collection of :class:`Spectrum` objects.

    Parameters
    ----------
    spectra : list of Spectrum, optional
        Initial spectra to populate the collection with.

    Examples
    --------
    >>> specs = [Spectrum(x, y, {"id": i}) for i in range(5)]
    >>> col = SpectrumCollection(specs)
    >>> len(col)
    5
    >>> col[0]
    Spectrum(x=..., y=..., metadata={'id': 0})
    >>> for s in col:
    ...     print(s.metadata["id"])
    """

    def __init__(self, spectra: Optional[List[Spectrum]] = None):
        self._spectra: List[Spectrum] = list(spectra) if spectra is not None else []

    # ── container protocol ──────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._spectra)

    def __getitem__(self, index: Union[int, slice]) -> Union[Spectrum, List[Spectrum]]:
        return self._spectra[index]

    def __iter__(self) -> Iterator[Spectrum]:
        return iter(self._spectra)

    def __repr__(self) -> str:
        return f"SpectrumCollection({len(self)} spectra)"

    # ── mutation ────────────────────────────────────────────────────────────

    def append(self, spectrum: Spectrum) -> None:
        """Append a single :class:`Spectrum` to the collection.

        Parameters
        ----------
        spectrum : Spectrum
        """
        if not isinstance(spectrum, Spectrum):
            raise TypeError(f"Expected Spectrum, got {type(spectrum).__name__}")
        self._spectra.append(spectrum)

    # ── serialisation ──────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save all spectra in the collection to a single compressed ``.npz`` file.

        Each spectrum is stored under indexed keys ``x_0``, ``y_0``,
        ``metadata_0``, …  A ``n_spectra`` entry records the total count.

        Parameters
        ----------
        path : str
            File path (``.npz`` extension recommended).
        """
        kwargs: dict[str, Any] = {"n_spectra": len(self._spectra)}
        for i, spec in enumerate(self._spectra):
            kwargs[f"x_{i}"] = spec.x
            kwargs[f"y_{i}"] = spec.y
            kwargs[f"metadata_{i}"] = json.dumps(spec.metadata)
        np.savez_compressed(path, **kwargs)

    @classmethod
    def load(cls, path: str) -> "SpectrumCollection":
        """Load a collection from a ``.npz`` file written by :meth:`save`.

        Parameters
        ----------
        path : str
            Path to the ``.npz`` file.

        Returns
        -------
        SpectrumCollection
        """
        data = np.load(path, allow_pickle=True)
        n = int(data["n_spectra"])
        spectra: List[Spectrum] = []
        for i in range(n):
            raw = data[f"metadata_{i}"]
            meta_str = raw.item() if hasattr(raw, "item") else raw
            spectra.append(
                Spectrum(
                    x=data[f"x_{i}"],
                    y=data[f"y_{i}"],
                    metadata=json.loads(meta_str),
                )
            )
        return cls(spectra)


# ═══════════════════════════════════════════════════════════════════════════════
# Singledispatch I/O functions
# ═══════════════════════════════════════════════════════════════════════════════


@singledispatch
def load_spectrum(path: Union[str, Spectrum]) -> Spectrum:
    """Load a single :class:`Spectrum` from a ``.npz`` file.

    When passed a :class:`Spectrum` directly, returns it unchanged (identity).

    Parameters
    ----------
    path : str or Spectrum
        File path or existing Spectrum object.

    Returns
    -------
    Spectrum
    """
    # default dispatch: ``str`` (and subclasses)
    return Spectrum.load(path)


@load_spectrum.register(Spectrum)
def _load_spectrum_identity(spec: Spectrum) -> Spectrum:
    """Return the spectrum as-is (identity dispatch)."""
    return spec


# ── load_spectra ─────────────────────────────────────────────────────────────


@singledispatch
def load_spectra(source) -> SpectrumCollection:
    """Load a :class:`SpectrumCollection` from a list of ``.npz`` paths.

    When passed a :class:`SpectrumCollection` directly, returns it unchanged.

    Parameters
    ----------
    source : list of str or SpectrumCollection
        List of paths or existing collection.

    Returns
    -------
    SpectrumCollection
    """
    raise TypeError(
        f"Cannot load spectra from {type(source).__name__}. "
        "Pass a list of paths or a SpectrumCollection."
    )


@load_spectra.register(list)
def _load_spectra_list(paths: list) -> SpectrumCollection:
    return SpectrumCollection([Spectrum.load(p) for p in paths])


@load_spectra.register(SpectrumCollection)
def _load_spectra_collection(coll: SpectrumCollection) -> SpectrumCollection:
    return coll


# ═══════════════════════════════════════════════════════════════════════════════
# Singledispatch: pandas DataFrame interop
# ═══════════════════════════════════════════════════════════════════════════════


@singledispatch
def to_dataframe(obj) -> pd.DataFrame:
    """Convert a spectrum or collection to a :class:`pandas.DataFrame`.

    **Single Spectrum** — returns a tall DataFrame::

        wavelength  intensity  <metadata keys>
        800.0       0.123      ...
        800.5       0.124      ...
        …           …          …

    **SpectrumCollection** — returns a wide DataFrame with one row per spectrum::

        sample_id  wavelength_0  wavelength_1  …  intensity_0  intensity_1  …
        0          800.0         800.5         …  0.123        0.124        …
        1          800.0         800.5         …  0.456        0.457        …

    Parameters
    ----------
    obj : Spectrum or SpectrumCollection

    Returns
    -------
    pandas.DataFrame
    """
    raise TypeError(f"Cannot convert {type(obj).__name__} to DataFrame")


@to_dataframe.register(Spectrum)
def _to_dataframe_spectrum(spec: Spectrum) -> pd.DataFrame:
    df = pd.DataFrame({"wavelength": spec.x, "intensity": spec.y})
    for k, v in spec.metadata.items():
        df[k] = v
    return df


@to_dataframe.register(SpectrumCollection)
def _to_dataframe_collection(coll: SpectrumCollection) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for spec in coll:
        row: dict[str, Any] = {
            "wavelength": spec.x,
            "intensity": spec.y,
        }
        row.update(spec.metadata)
        rows.append(row)
    return pd.DataFrame(rows)


# ── from_dataframe ───────────────────────────────────────────────────────────


@singledispatch
def from_dataframe(
    df,
    wavelength_col: str = "wavelength",
    intensity_col: str = "intensity",
    metadata_cols: Optional[list[str]] = None,
) -> Spectrum:
    """Create a :class:`Spectrum` from a :class:`pandas.DataFrame`.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data.
    wavelength_col : str, default ``"wavelength"``
        Column holding wavelength values.
    intensity_col : str, default ``"intensity"``
        Column holding intensity values.
    metadata_cols : list of str, optional
        Columns to treat as metadata.  Defaults to all columns other than
        ``wavelength_col`` and ``intensity_col``.

    Returns
    -------
    Spectrum
    """
    raise TypeError(f"Cannot create Spectrum from {type(df).__name__}")


@from_dataframe.register(pd.DataFrame)
def _from_dataframe(
    df: pd.DataFrame,
    wavelength_col: str = "wavelength",
    intensity_col: str = "intensity",
    metadata_cols: Optional[list[str]] = None,
) -> Spectrum:
    if metadata_cols is None:
        metadata_cols = [c for c in df.columns if c not in (wavelength_col, intensity_col)]
    x = df[wavelength_col].values.astype(float)
    y = df[intensity_col].values.astype(float)
    metadata: dict[str, Any] = {}
    for c in metadata_cols:
        val = df[c].values
        metadata[c] = val[0].item() if hasattr(val[0], "item") else val[0]
    return Spectrum(x=x, y=y, metadata=metadata)


# ═══════════════════════════════════════════════════════════════════════════════
# Singledispatch: resample
# ═══════════════════════════════════════════════════════════════════════════════


@singledispatch
def resample(
    obj: Union[Spectrum, SpectrumCollection],
    new_x: np.ndarray,
) -> Union[Spectrum, SpectrumCollection]:
    """Resample spectrum / spectra to a common wavelength grid.

    Uses :func:`numpy.interp` for nearest-neighbour interpolation.  Values
    outside the original range are clamped to the nearest boundary value.

    Returns a **new** object; the original is never modified.

    Parameters
    ----------
    obj : Spectrum or SpectrumCollection
    new_x : np.ndarray
        Target wavelength grid (1-D).

    Returns
    -------
    Spectrum or SpectrumCollection
    """
    raise TypeError(f"Cannot resample {type(obj).__name__}")


@resample.register(Spectrum)
def _resample_spectrum(spec: Spectrum, new_x: np.ndarray) -> Spectrum:
    y_new = np.interp(new_x, spec.x, spec.y)
    return Spectrum(x=new_x.copy(), y=y_new, metadata=dict(spec.metadata))


@resample.register(SpectrumCollection)
def _resample_collection(coll: SpectrumCollection, new_x: np.ndarray) -> SpectrumCollection:
    return SpectrumCollection([resample(spec, new_x) for spec in coll])

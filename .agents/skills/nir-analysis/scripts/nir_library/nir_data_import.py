"""
nir_data_import.py — Spectral data loading for NIR spectroscopy.

Supports three formats:
  - **CSV**      — standard tabular format (first column: wavelength)
  - **OPUS**     — Bruker OPUS binary format (via optional ``brukeropusreader``)
  - **JCAMP-DX** — IUPAC spectroscopy standard (.jdx / .dx / .jcamp)

All importers return a :class:`~nir_core.SpectrumCollection` so that downstream
skills (preprocessing, modelling, visualisation) receive data in the canonical
NIR skill-ecosystem format.
"""

from __future__ import annotations

import csv
import os
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── Import nir_core (canonical data contract) ────────────────────────────
try:  # Package import
    from .nir_core import Spectrum, SpectrumCollection
except ImportError:  # Direct module import for standalone use
    from nir_core import Spectrum, SpectrumCollection


# ═══════════════════════════════════════════════════════════════════════════════
# CSV Import
# ═══════════════════════════════════════════════════════════════════════════════


def import_csv(path: str) -> SpectrumCollection:
    """Import spectral data from a CSV file.

    **Expected format:**

    .. code-block:: text

        wavelength,sample1,sample2,sample3
        800,0.123,0.456,0.789
        900,0.234,0.567,0.890
        ...

    * First column  = wavelength / wavenumber (x).
    * Remaining columns = sample spectra (one column per spectrum).
    * First row is treated as a **header** (column names become sample IDs).

    Parameters
    ----------
    path : str
        Path to the CSV file.

    Returns
    -------
    SpectrumCollection
        One :class:`~nir_core.Spectrum` per data column.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the CSV has fewer than two columns or fewer than two data rows.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"CSV file not found: {path}")

    with open(path, encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        rows = list(reader)

    nrows, ncols = len(rows), len(rows[0]) if rows else 0

    if nrows < 2:
        raise ValueError(
            f"CSV must have a header row plus ≥1 data row; got {nrows} rows"
        )
    if ncols < 2:
        raise ValueError(
            f"CSV must have ≥2 columns (wavelength + at least one spectrum); "
            f"got {ncols}"
        )

    header = rows[0]
    sample_names = [str(col).strip() for col in header[1:]]

    wavelengths: List[float] = []
    data_cols: List[List[float]] = [[] for _ in range(ncols - 1)]

    for row in rows[1:]:
        if len(row) != ncols:
            continue  # skip malformed rows silently
        try:
            wl = float(row[0].strip())
        except (ValueError, IndexError):
            continue
        wavelengths.append(wl)
        for i in range(ncols - 1):
            try:
                data_cols[i].append(float(row[i + 1].strip()))
            except (ValueError, IndexError):
                data_cols[i].append(np.nan)

    if len(wavelengths) < 2:
        raise ValueError(
            f"CSV has insufficient data rows (need ≥2, got {len(wavelengths)})"
        )

    x = np.array(wavelengths, dtype=float)
    spectra: List[Spectrum] = []
    for i, y_vals in enumerate(data_cols):
        y = np.array(y_vals, dtype=float)
        metadata: Dict[str, Any] = {
            "filename": os.path.basename(path),
            "sample_id": sample_names[i] if i < len(sample_names)
                         else f"sample_{i}",
            "format": "csv",
        }
        spectra.append(Spectrum(x=x.copy(), y=y, metadata=metadata))

    return SpectrumCollection(spectra)


# ═══════════════════════════════════════════════════════════════════════════════
# OPUS Import (via optional ``brukeropusreader``)
# ═══════════════════════════════════════════════════════════════════════════════


def import_opus(path: str) -> SpectrumCollection:
    """Import spectral data from a Bruker OPUS binary file.

    Requires the third-party package ``brukeropusreader``
    (``pip install brukeropusreader``).

    Parameters
    ----------
    path : str
        Path to the OPUS file.

    Returns
    -------
    SpectrumCollection
        Spectra found in the file.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ImportError
        If ``brukeropusreader`` is not installed.
    ValueError
        If the file cannot be parsed.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"OPUS file not found: {path}")

    try:
        from brukeropusreader import read_file  # type: ignore[import-untyped]
    except ImportError:
        raise ImportError(
            "brukeropusreader is required to read OPUS files. "
            "Install:  pip install brukeropusreader"
        )

    try:
        opus_data = read_file(path)
    except Exception as exc:
        raise ValueError(f"Failed to read OPUS file '{path}': {exc}") from exc

    # brukeropusreader exposes spectra as a ``.spectra`` list, or the object
    # itself may contain ``.x`` / ``.y`` for single-spectrum files.
    raw_spectra: list[Any]
    if hasattr(opus_data, "spectra") and opus_data.spectra:
        raw_spectra = opus_data.spectra
    else:
        raw_spectra = [opus_data]

    spectra: List[Spectrum] = []
    for i, raw in enumerate(raw_spectra):
        try:
            x = np.asarray(
                getattr(raw, "x", None) or raw.get("x", None), dtype=float
            )
            y = np.asarray(
                getattr(raw, "y", None) or raw.get("y", None), dtype=float
            )
        except (TypeError, ValueError, AttributeError):
            continue

        if x.ndim != 1 or y.ndim != 1 or x.size == 0 or y.size == 0:
            continue

        metadata: Dict[str, Any] = {
            "filename": os.path.basename(path),
            "format": "opus",
            "sample_id": f"opus_spectrum_{i}",
        }
        spectra.append(Spectrum(x=x, y=y, metadata=metadata))

    if not spectra:
        warnings.warn(f"No valid spectra extracted from OPUS file: {path}")

    return SpectrumCollection(spectra)


# ═══════════════════════════════════════════════════════════════════════════════
# JCAMP-DX Import
# ═══════════════════════════════════════════════════════════════════════════════


def import_jcamp(path: str) -> SpectrumCollection:
    """Import spectral data from a JCAMP-DX file.

    Supports a subset of the JCAMP-DX 4.24 / 5.01 standard:

    * ``##TITLE=``, ``##JCAMP-DX=``
    * ``##DATA TYPE=``, ``##XUNITS=``, ``##YUNITS=``
    * ``##FIRSTX=``, ``##LASTX=``, ``##NPOINTS=``, ``##DELTAX=``
    * ``##FACTOR=`` (simple scaling support)
    * Data formats: ``##XYDATA=(X++(Y..Y))``, ``##PEAK TABLE=``
    * ``##LINK`` to next block
    * ``##END=`` termination
    * ``$$`` comments

    Parameters
    ----------
    path : str
        Path to the JCAMP-DX file (.jdx, .dx, or .jcamp).

    Returns
    -------
    SpectrumCollection
        One :class:`~nir_core.Spectrum` per data block found in the file.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the content cannot be interpreted as JCAMP-DX.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"JCAMP-DX file not found: {path}")

    with open(path, encoding="utf-8", errors="replace") as f:
        content = f.read()

    blocks = _split_jcamp_blocks(content)

    if not blocks:
        raise ValueError(f"No JCAMP-DX blocks found in '{path}'")

    spectra: List[Spectrum] = []
    for block in blocks:
        try:
            spec = _parse_jcamp_block(block, path)
            if spec is not None:
                spectra.append(spec)
        except Exception as exc:
            warnings.warn(f"Skipping JCAMP-DX block: {exc}")

    if not spectra:
        warnings.warn(f"No valid spectra parsed from JCAMP-DX file: {path}")

    return SpectrumCollection(spectra)


# ── JCAMP-DX helpers ──────────────────────────────────────────────────────────


# Pattern to detect the start of a labelled data block.
# Only ``##TITLE=`` is used as a block separator because every JCAMP-DX
# block is required to start with a title; ``##JCAMP-DX=`` appears *within*
# the same block as ``##TITLE=`` and must not trigger a split.
_RE_BLOCK_START = re.compile(
    r"^##TITLE\s*=", re.IGNORECASE | re.MULTILINE
)
_RE_BLOCK_END = re.compile(r"^##END=", re.MULTILINE | re.IGNORECASE)


def _split_jcamp_blocks(content: str) -> List[str]:
    """Split multi-block JCAMP-DX content into individual data blocks."""
    # Find all ``##TITLE=`` boundaries
    starts = [m.start() for m in _RE_BLOCK_START.finditer(content)]
    ends = [m.start() for m in _RE_BLOCK_END.finditer(content)]

    if not starts:
        # No explicit block markers → treat whole content as one block
        return [content]

    # Build block ranges
    blocks: List[str] = []
    for s_idx, start in enumerate(starts):
        # The block ends at the next block start (or at ``##END=``)
        next_start = starts[s_idx + 1] if s_idx + 1 < len(starts) else len(content)
        # Find the nearest ``##END=`` before next_start
        end_pos = None
        for e in ends:
            if start < e < next_start:
                end_pos = e
        # Find the line after ##END=
        block_end = (end_pos + len("##END=") + 1) if end_pos else next_start
        # Actually find the newline after ##END=
        if end_pos is not None:
            nl = content.find("\n", end_pos)
            block_end = nl + 1 if nl != -1 else end_pos + 6

        block = content[start:block_end].strip()
        if block:
            blocks.append(block)

    return blocks if blocks else [content]


def _parse_jcamp_block(block: str, path: str) -> Optional[Spectrum]:
    """Parse a single JCAMP-DX data block into a Spectrum."""
    lines = block.split("\n")
    metadata: Dict[str, Any] = {
        "filename": os.path.basename(path),
        "format": "jcamp-dx",
    }
    title = ""

    # ── 1. Parse header key-value lines ─────────────────────────────────
    data_start: Optional[int] = None
    xydata_format: Optional[str] = None

    for i, line in enumerate(lines):
        stripped = line.strip()

        # Skip comments and blank lines
        if not stripped or stripped.startswith("$$"):
            continue

        if stripped.upper().startswith("##END"):
            break

        if stripped.startswith("##"):
            eq_idx = stripped.find("=")
            if eq_idx == -1:
                continue
            key = stripped[2:eq_idx].strip()
            value = stripped[eq_idx + 1 :].strip()

            # Strip trailing ``$$`` comment
            comment_idx = value.find("$$")
            if comment_idx != -1:
                value = value[:comment_idx].strip()

            key_upper = key.upper()

            if key_upper == "TITLE":
                title = value
                metadata["title"] = value
            elif key_upper == "JCAMP-DX":
                metadata["jcamp_version"] = value
            elif key_upper == "DATA TYPE":
                metadata["data_type"] = value
            elif key_upper == "XUNITS":
                metadata["x_units"] = value
            elif key_upper == "YUNITS":
                metadata["y_units"] = value
            elif key_upper == "FIRSTX":
                metadata["first_x"] = _parse_float(value)
            elif key_upper == "LASTX":
                metadata["last_x"] = _parse_float(value)
            elif key_upper == "NPOINTS":
                metadata["npoints"] = _parse_int(value)
            elif key_upper == "DELTAX":
                metadata["delta_x"] = _parse_float(value)
            elif key_upper == "FACTOR":
                metadata["factor"] = _parse_float(value)
            elif key_upper.startswith("XYDATA"):
                data_start = i + 1
                xydata_format = "xydata"
            elif key_upper.startswith("PEAK TABLE"):
                data_start = i + 1
                xydata_format = "peak_table"
    # ── end for ───────────────────────────────────────────────────────

    if data_start is None or data_start >= len(lines):
        return None

    # ── 2. Parse data values ──────────────────────────────────────────
    if xydata_format == "peak_table":
        xy_pairs = _parse_peak_table(lines[data_start:])
    else:
        xy_pairs = _parse_xydata_lines(lines[data_start:])

    if not xy_pairs or len(xy_pairs) < 2:
        return None

    x = np.array([p[0] for p in xy_pairs], dtype=float)
    y = np.array([p[1] for p in xy_pairs], dtype=float)

    metadata["sample_id"] = title or os.path.splitext(os.path.basename(path))[0]

    # Apply FACTOR scaling if present
    factor = metadata.get("factor")
    if factor is not None and factor != 1.0:
        y = y * factor

    return Spectrum(x=x, y=y, metadata=metadata)


def _parse_float(value: str) -> Optional[float]:
    """Safely parse a float, returning ``None`` on failure."""
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _parse_int(value: str) -> Optional[int]:
    """Safely parse an int, returning ``None`` on failure."""
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _parse_xydata_lines(data_lines: List[str]) -> List[Tuple[float, float]]:
    """Parse ``##XYDATA=(X++(Y..Y))`` lines into ``(x, y)`` pairs.

    Handles:
    * One X per line, one Y per line (standard spectral format).
    * One X per line, multiple Y values (multi-column packed data).
    * Alternating X Y X Y … pairs on a single line.
    * ``##END=`` and ``$$`` comment termination.
    """
    pairs: List[Tuple[float, float]] = []

    for line in data_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("$$") or stripped.startswith("##END"):
            break
        if stripped.startswith("##"):
            continue  # skip stray headers

        parts = stripped.split()
        if len(parts) < 2:
            continue

        try:
            first = float(parts[0])
            rest = [float(p) for p in parts[1:]]
        except ValueError:
            continue

        if len(rest) == 0:
            continue
        elif len(rest) == 1:
            # Standard: X Y
            pairs.append((first, rest[0]))
        elif len(parts) >= 3 and len(parts) % 2 == 1:
            # Multi-column packed: X Y1 Y2 Y3 … → treat as separate points
            # X at same position, multiple Y values
            for yv in rest:
                pairs.append((first, yv))
        else:
            # Alternating X Y X Y pairs
            all_vals = [first] + rest
            for j in range(0, len(all_vals) - 1, 2):
                pairs.append((all_vals[j], all_vals[j + 1]))

    return pairs


def _parse_peak_table(data_lines: List[str]) -> List[Tuple[float, float]]:
    """Parse ``##PEAK TABLE=`` lines (X Y pairs, one per line)."""
    pairs: List[Tuple[float, float]] = []
    for line in data_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("$$") or stripped.startswith("##END"):
            break
        if stripped.startswith("##"):
            continue
        parts = stripped.split()
        if len(parts) < 2:
            continue
        try:
            pairs.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    return pairs


# ═══════════════════════════════════════════════════════════════════════════════
# Auto-Import (format detection by extension)
# ═══════════════════════════════════════════════════════════════════════════════


_EXT_MAP: Dict[str, str] = {
    ".csv": "csv",
    ".opus": "opus",
    ".0": "opus",       # Bruker OPUS / SPA
    ".jdx": "jcamp",
    ".dx": "jcamp",
    ".jcamp": "jcamp",
}


def auto_import(path: str) -> SpectrumCollection:
    """Auto-detect file format by extension and import.

    Supported extensions:

    ========= ============
    Extension Format
    ========= ============
    ``.csv``  :func:`import_csv`
    ``.opus`` :func:`import_opus`
    ``.0``    :func:`import_opus` (Bruker OPUS)
    ``.jdx``  :func:`import_jcamp`
    ``.dx``   :func:`import_jcamp`
    ``.jcamp``:func:`import_jcamp`
    ========= ============

    Parameters
    ----------
    path : str
        Path to the spectral data file.

    Returns
    -------
    SpectrumCollection

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the extension is not recognised.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    fmt = _EXT_MAP.get(ext)

    if fmt is None:
        raise ValueError(
            f"Unknown extension '{ext}'. Supported: "
            f"{', '.join(sorted(_EXT_MAP))}"
        )

    if fmt == "csv":
        return import_csv(path)
    elif fmt == "opus":
        return import_opus(path)
    elif fmt == "jcamp":
        return import_jcamp(path)
    else:
        raise ValueError(f"Unhandled format '{fmt}' for path '{path}'")


# ═══════════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════════


def validate_spectra(
    x: np.ndarray,
    y_list: List[np.ndarray],
    metadata_list: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Validate a set of spectra for consistency and data quality.

    Checks performed:

    1. **Wavelength consistency** — every ``y`` has the same length as ``x``.
    2. **Monotonicity** — ``x`` is strictly increasing.
    3. **Missing values** — no ``NaN`` or ``Inf`` in ``x`` or ``y``.
    4. **Degenerate spectra** — all-zero or constant-valued ``y``.

    Parameters
    ----------
    x : np.ndarray
        Shared wavelength array, shape ``(n,)``.
    y_list : list of np.ndarray
        List of intensity arrays, each shape ``(n,)``.
    metadata_list : list of dict
        Metadata for each spectrum.

    Returns
    -------
    dict
        With keys:

        * ``valid`` (``bool``) — ``True`` when *no* issues were found.
        * ``n_spectra`` (``int``) — number of spectra checked.
        * ``issues`` (``list[str]``) — human-readable issue descriptions.
        * ``details`` (``dict``) — per-spectrum issue tags.
    """
    issues: List[str] = []
    n_spectra = len(y_list)
    expected_n = len(x)
    per_spec_issues: List[List[str]] = [[] for _ in range(n_spectra)]

    # ── x vector checks ───────────────────────────────────────────────
    axis_direction = "single-point"
    if len(x) > 1:
        dx = np.diff(x)
        if np.all(dx > 0):
            axis_direction = "increasing"
        elif np.all(dx < 0):
            axis_direction = "decreasing"
        else:
            issues.append(
                "x is not strictly monotonic (mixed direction or duplicate value)"
            )

    if np.any(np.isnan(x)):
        n_nan = int(np.sum(np.isnan(x)))
        issues.append(f"x contains {n_nan} NaN value(s)")

    if np.any(np.isinf(x)):
        n_inf = int(np.sum(np.isinf(x)))
        issues.append(f"x contains {n_inf} Inf value(s)")

    # ── per-spectrum checks ────────────────────────────────────────────
    for i, y in enumerate(y_list):
        sy = np.asarray(y)

        # Length
        if sy.shape != (expected_n,):
            issues.append(
                f"Spectrum {i}: y shape {sy.shape} != x shape ({expected_n},)"
            )
            per_spec_issues[i].append("length_mismatch")

        # NaN
        n_nan_spec = int(np.sum(np.isnan(sy)))
        if n_nan_spec:
            issues.append(f"Spectrum {i}: {n_nan_spec} NaN value(s) in y")
            per_spec_issues[i].append("nan_values")

        # Inf
        n_inf_spec = int(np.sum(np.isinf(sy)))
        if n_inf_spec:
            issues.append(f"Spectrum {i}: {n_inf_spec} Inf value(s) in y")
            per_spec_issues[i].append("inf_values")

        # All zero
        if len(sy) > 0 and np.all(sy == 0):
            issues.append(f"Spectrum {i}: all y values are zero")
            per_spec_issues[i].append("all_zero")

        # Constant (but not zero — avoid double-count)
        if len(set(sy[~np.isnan(sy)])) == 1 and not np.all(sy == 0):
            issues.append(f"Spectrum {i}: y values are constant (non-zero)")
            per_spec_issues[i].append("constant_values")

    # ── metadata list length guard ─────────────────────────────────────
    if len(metadata_list) != n_spectra:
        issues.append(
            f"metadata_list length ({len(metadata_list)}) != "
            f"n_spectra ({n_spectra})"
        )

    return {
        "valid": len(issues) == 0,
        "n_spectra": n_spectra,
        "issues": issues,
        "details": {
            "per_spectrum": per_spec_issues,
            "axis_direction": axis_direction,
        },
    }

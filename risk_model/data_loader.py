"""
Data ingestion and cleaning for OHLCV price history.

Handles the common vendor CSV format (e.g. Investing.com-style exports) with
thousands separators, ``%`` change columns, and ``K``/``M``/``B``-suffixed
volume strings, and normalizes it into a canonical, analysis-ready schema.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: Canonical column names produced by :func:`load_price_history`.
CANONICAL_COLUMNS = ["date", "open", "high", "low", "close", "volume"]

_VOLUME_SUFFIX_MULTIPLIERS = {"K": 1e3, "M": 1e6, "B": 1e9}


def _parse_numeric(value: object) -> float:
    """Parse a numeric field that may contain thousands separators.

    Parameters
    ----------
    value : object
        Raw cell value, e.g. ``"4,043.00"``.

    Returns
    -------
    float
        Parsed numeric value. Returns ``NaN`` if parsing fails.
    """
    try:
        return float(str(value).replace(",", "").strip())
    except (ValueError, TypeError):
        return np.nan


def _parse_volume(value: object) -> float:
    """Parse a volume field with an optional K/M/B suffix.

    Parameters
    ----------
    value : object
        Raw cell value, e.g. ``"52.80K"`` or ``"1.2M"``.

    Returns
    -------
    float
        Parsed volume in absolute share units. Returns ``NaN`` if parsing
        fails or the field is empty.
    """
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return np.nan
    suffix = text[-1].upper()
    if suffix in _VOLUME_SUFFIX_MULTIPLIERS:
        try:
            return float(text[:-1]) * _VOLUME_SUFFIX_MULTIPLIERS[suffix]
        except ValueError:
            return np.nan
    return _parse_numeric(text)


def load_price_history(
    path: str | Path,
    date_column: str = "Date",
    close_column: str = "Price",
    open_column: str = "Open",
    high_column: str = "High",
    low_column: str = "Low",
    volume_column: str = "Vol.",
    date_format: str = "%m/%d/%Y",
) -> pd.DataFrame:
    """Load and normalize a vendor OHLCV CSV export into a canonical schema.

    Parameters
    ----------
    path : str or Path
        Path to the source CSV file.
    date_column, close_column, open_column, high_column, low_column,
    volume_column : str
        Source column names in the raw file. Defaults match a common
        Investing.com-style export.
    date_format : str
        ``strptime``-compatible date format for the source date column.

    Returns
    -------
    pandas.DataFrame
        DataFrame sorted ascending by date with columns
        ``["date", "open", "high", "low", "close", "volume"]``, indexed by
        a default integer range index (not by date, to keep downstream
        operations explicit).

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the resulting frame contains no valid rows after cleaning.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Price history file not found: {path}")

    raw = pd.read_csv(path)

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(raw[date_column], format=date_format)
    out["open"] = raw[open_column].apply(_parse_numeric)
    out["high"] = raw[high_column].apply(_parse_numeric)
    out["low"] = raw[low_column].apply(_parse_numeric)
    out["close"] = raw[close_column].apply(_parse_numeric)
    out["volume"] = raw[volume_column].apply(_parse_volume)

    out = out.sort_values("date").reset_index(drop=True)
    out = out.dropna(subset=["close"]).reset_index(drop=True)

    if out.empty:
        raise ValueError(f"No valid rows parsed from {path}")

    _validate_ohlc(out)
    return out


def _validate_ohlc(df: pd.DataFrame) -> None:
    """Run basic data-quality checks on an OHLC frame.

    Emits a ``UserWarning`` (rather than raising) for anomalies, since real
    vendor data frequently contains benign edge cases (e.g. suspended
    trading days with High == Low == Close).

    Parameters
    ----------
    df : pandas.DataFrame
        Canonical OHLCV frame as produced by :func:`load_price_history`.
    """
    import warnings

    n_dupes = df["date"].duplicated().sum()
    if n_dupes:
        warnings.warn(f"{n_dupes} duplicate dates found in price history.", stacklevel=2)

    bad_range = (df["high"] < df["low"]).sum()
    if bad_range:
        warnings.warn(f"{bad_range} rows have High < Low.", stacklevel=2)

    non_positive = (df["close"] <= 0).sum()
    if non_positive:
        warnings.warn(f"{non_positive} rows have non-positive close price.", stacklevel=2)

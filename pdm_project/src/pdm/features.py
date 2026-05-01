"""Tabular feature engineering for the classical baselines.

Given a dataframe with sliding-window structure already implicit (each row
is one cycle), we summarise the last ``window_size`` cycles per unit/cycle
into a feature vector consisting of the raw values plus rolling statistics.
This vector becomes the input for ``LogisticRegression`` and ``RandomForest``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    window: int = 30,
    stats: tuple[str, ...] = ("mean", "std", "min", "max"),
) -> pd.DataFrame:
    """Compute per-unit rolling-window statistics aligned to the cycle axis.

    Returns a dataframe with the original columns plus
    ``<feature>_<stat>_w<window>`` columns. Rows where the window is not yet
    full are NaN; callers typically drop or backfill those.
    """
    parts: list[pd.DataFrame] = []
    for _, sub in df.groupby("unit", sort=True):
        sub = sub.sort_values("cycle").copy()
        rolled = sub[feature_cols].rolling(window=window, min_periods=1)
        for stat in stats:
            agg = getattr(rolled, stat)()
            agg = agg.add_suffix(f"_{stat}_w{window}")
            sub = pd.concat([sub, agg], axis=1)
        # First derivative (slope) approximated with diff
        slope = sub[feature_cols].diff().rolling(window=window, min_periods=1).mean()
        slope = slope.add_suffix(f"_slope_w{window}")
        sub = pd.concat([sub, slope], axis=1)
        parts.append(sub)
    out = pd.concat(parts, axis=0)
    out = out.fillna(0.0)
    return out


def tabular_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
    window: int = 30,
    target_col: str = "RUL",
    classification_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, list[str]]:
    """Return matrix X for tabular models and the corresponding targets."""
    df_feat = rolling_features(df, feature_cols, window=window)
    extra_cols = [
        c for c in df_feat.columns
        if any(suffix in c for suffix in ("_mean_w", "_std_w", "_min_w", "_max_w", "_slope_w"))
    ]
    cols = feature_cols + extra_cols
    X = df_feat[cols].to_numpy(dtype=np.float32)
    y = df_feat[target_col].to_numpy(dtype=np.float32)
    y_cls = (
        df_feat[classification_col].to_numpy(dtype=np.float32)
        if classification_col else None
    )
    units = df_feat["unit"].to_numpy(dtype=np.int64)
    return X, y, y_cls, units, cols


def last_row_per_unit(
    df: pd.DataFrame,
    feature_cols: list[str],
    window: int = 30,
    target_col: str = "RUL",
    classification_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, list[str]]:
    """Take only the final cycle of each unit (test-time evaluation)."""
    df_feat = rolling_features(df, feature_cols, window=window)
    extra_cols = [
        c for c in df_feat.columns
        if any(suffix in c for suffix in ("_mean_w", "_std_w", "_min_w", "_max_w", "_slope_w"))
    ]
    cols = feature_cols + extra_cols
    last = df_feat.sort_values(["unit", "cycle"]).groupby("unit").tail(1)
    X = last[cols].to_numpy(dtype=np.float32)
    y = last[target_col].to_numpy(dtype=np.float32)
    y_cls = (
        last[classification_col].to_numpy(dtype=np.float32)
        if classification_col else None
    )
    units = last["unit"].to_numpy(dtype=np.int64)
    return X, y, y_cls, units, cols

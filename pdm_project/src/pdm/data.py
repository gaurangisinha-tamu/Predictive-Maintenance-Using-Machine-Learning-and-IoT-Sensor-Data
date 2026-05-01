"""Data loading and preprocessing for NASA C-MAPSS.

The raw archive ships four sub-datasets (FD001..FD004), each consisting of
``train_FD00x.txt`` (run-to-failure trajectories), ``test_FD00x.txt``
(truncated trajectories), and ``RUL_FD00x.txt`` (the true remaining-useful-
life of each test trajectory at its last observed cycle).

Columns: unit, cycle, op_setting_{1,2,3}, sensor_{1..21}.
(Although the README mentions 26 sensors, only 21 are populated in the
released data; we follow the de-facto convention.)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

OP_COLS = [f"op_setting_{i}" for i in (1, 2, 3)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ID_COLS = ["unit", "cycle"]
ALL_COLS = ID_COLS + OP_COLS + SENSOR_COLS

# Sensors that are flat / nearly-constant in FD001 & FD003 and are commonly
# dropped in the literature (Heimes 2008; Zheng et al. 2017).
LOW_INFO_SENSORS_FD001_3 = [
    "sensor_1", "sensor_5", "sensor_6", "sensor_10",
    "sensor_16", "sensor_18", "sensor_19",
]


@dataclass
class CMAPSSSubset:
    """In-memory bundle holding a single FD00x sub-dataset."""

    name: str
    train: pd.DataFrame              # has 'unit','cycle',ops,sensors,'RUL'
    test: pd.DataFrame               # same schema; 'RUL' is the truth at last test cycle
    test_rul: pd.Series              # one entry per test unit (true RUL at last cycle)
    sensor_cols: list[str]
    feature_cols: list[str]          # ops + sensors used as model inputs
    scaler: StandardScaler | None = None
    op_clusterer: KMeans | None = None  # only for multi-condition subsets


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _read_cmapss_txt(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    # Some mirrors include trailing whitespace columns; keep first 26.
    df = df.iloc[:, : len(ALL_COLS)]
    df.columns = ALL_COLS
    return df


def load_subset(name: str, raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    raw_dir = Path(raw_dir)
    train = _read_cmapss_txt(raw_dir / f"train_{name}.txt")
    test = _read_cmapss_txt(raw_dir / f"test_{name}.txt")
    rul = pd.read_csv(raw_dir / f"RUL_{name}.txt", header=None).iloc[:, 0]
    rul.index = np.arange(1, len(rul) + 1)  # unit ids are 1-indexed
    rul.name = "RUL"
    return train, test, rul


# ---------------------------------------------------------------------------
# RUL labeling
# ---------------------------------------------------------------------------

def add_train_rul(df: pd.DataFrame, cap: int | None = 125) -> pd.DataFrame:
    """Compute remaining cycles to failure for each engine in the training set.

    With a piece-wise linear cap (Heimes 2008): ``RUL = min(true_RUL, cap)``.
    """
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    if cap is not None:
        df["RUL"] = df["RUL"].clip(upper=cap)
    return df


def add_test_rul(df: pd.DataFrame, true_rul_at_last: pd.Series, cap: int | None = 125) -> pd.DataFrame:
    """Reconstruct the per-cycle RUL for the test set.

    For test unit *u*, the last observed cycle has RUL ``true_rul_at_last[u]``.
    Earlier cycles have proportionally higher RUL.
    """
    df = df.copy()
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    end_rul = df["unit"].map(true_rul_at_last).astype(float)
    df["RUL"] = end_rul + (last_cycle - df["cycle"])
    if cap is not None:
        df["RUL"] = df["RUL"].clip(upper=cap)
    return df


def add_failure_label(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Binary target: will the engine fail within ``horizon`` cycles?"""
    df = df.copy()
    df[f"fail_in_{horizon}"] = (df["RUL"] <= horizon).astype(np.int8)
    return df


# ---------------------------------------------------------------------------
# Operating-condition handling (FD002 / FD004)
# ---------------------------------------------------------------------------

def fit_op_clusterer(df: pd.DataFrame, n_clusters: int = 6, random_state: int = 0) -> KMeans:
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    km.fit(df[OP_COLS].values)
    return km


def assign_op_regime(df: pd.DataFrame, km: KMeans) -> pd.DataFrame:
    df = df.copy()
    df["op_regime"] = km.predict(df[OP_COLS].values)
    return df


# ---------------------------------------------------------------------------
# Feature scaling
# ---------------------------------------------------------------------------

def select_sensor_columns(name: str, drop_constant: bool = True) -> list[str]:
    if drop_constant and name in {"FD001", "FD003"}:
        return [c for c in SENSOR_COLS if c not in LOW_INFO_SENSORS_FD001_3]
    return list(SENSOR_COLS)


def fit_global_scaler(df: pd.DataFrame, feature_cols: list[str]) -> StandardScaler:
    sc = StandardScaler()
    sc.fit(df[feature_cols].values)
    return sc


def fit_per_condition_scaler(
    df: pd.DataFrame, feature_cols: list[str]
) -> dict[int, StandardScaler]:
    scalers: dict[int, StandardScaler] = {}
    for regime, sub in df.groupby("op_regime"):
        sc = StandardScaler()
        sc.fit(sub[feature_cols].values)
        scalers[int(regime)] = sc
    return scalers


def apply_scaler(df: pd.DataFrame, feature_cols: list[str], scaler: StandardScaler) -> pd.DataFrame:
    df = df.copy()
    df[feature_cols] = scaler.transform(df[feature_cols].values)
    return df


def apply_per_condition_scaler(
    df: pd.DataFrame,
    feature_cols: list[str],
    scalers: dict[int, StandardScaler],
) -> pd.DataFrame:
    df = df.copy()
    out = df[feature_cols].values.copy()
    for regime, sc in scalers.items():
        mask = (df["op_regime"].values == regime)
        if mask.any():
            out[mask] = sc.transform(df.loc[mask, feature_cols].values)
    df[feature_cols] = out
    return df


# ---------------------------------------------------------------------------
# High-level pipeline
# ---------------------------------------------------------------------------

def preprocess_subset(
    name: str,
    raw_dir: str | Path,
    rul_cap: int = 125,
    failure_horizon: int = 30,
    drop_constant_sensors: bool = True,
    use_per_condition_norm: bool = False,
) -> CMAPSSSubset:
    train, test, true_rul = load_subset(name, raw_dir)

    train = add_train_rul(train, cap=rul_cap)
    test = add_test_rul(test, true_rul, cap=rul_cap)
    train = add_failure_label(train, failure_horizon)
    test = add_failure_label(test, failure_horizon)

    sensor_cols = select_sensor_columns(name, drop_constant=drop_constant_sensors)
    feature_cols = OP_COLS + sensor_cols

    op_clusterer: KMeans | None = None
    if use_per_condition_norm:
        op_clusterer = fit_op_clusterer(pd.concat([train, test], axis=0))
        train = assign_op_regime(train, op_clusterer)
        test = assign_op_regime(test, op_clusterer)
        scalers = fit_per_condition_scaler(train, feature_cols)
        train = apply_per_condition_scaler(train, feature_cols, scalers)
        test = apply_per_condition_scaler(test, feature_cols, scalers)
        # Use a representative scaler so downstream "scaler" attribute works,
        # but per-condition application has already been done.
        scaler = next(iter(scalers.values()))
    else:
        scaler = fit_global_scaler(train, feature_cols)
        train = apply_scaler(train, feature_cols, scaler)
        test = apply_scaler(test, feature_cols, scaler)

    return CMAPSSSubset(
        name=name,
        train=train,
        test=test,
        test_rul=true_rul,
        sensor_cols=sensor_cols,
        feature_cols=feature_cols,
        scaler=scaler,
        op_clusterer=op_clusterer,
    )


# ---------------------------------------------------------------------------
# Sliding windows
# ---------------------------------------------------------------------------

def build_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int,
    stride: int = 1,
    target_col: str = "RUL",
    classification_col: str | None = None,
    drop_short: bool = False,
    pad_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Convert per-cycle records into (window x feature) arrays.

    Returns
    -------
    X : ndarray of shape (n_windows, window_size, n_features)
    y : ndarray of shape (n_windows,)              -- target_col at window end
    y_cls : ndarray or None                        -- classification target at end
    units : ndarray of shape (n_windows,)          -- engine id of each window
    """
    X_chunks, y_chunks, y_cls_chunks, unit_chunks = [], [], [], []
    n_feat = len(feature_cols)

    for unit, sub in df.groupby("unit", sort=True):
        sub = sub.sort_values("cycle")
        feats = sub[feature_cols].to_numpy(dtype=np.float32)
        rul = sub[target_col].to_numpy(dtype=np.float32)
        cls = (
            sub[classification_col].to_numpy(dtype=np.float32)
            if classification_col is not None
            else None
        )
        n = len(sub)

        if n < window_size:
            if drop_short:
                continue
            # left-pad shorter trajectories so we still keep the unit
            pad_len = window_size - n
            padded = np.full((window_size, n_feat), pad_value, dtype=np.float32)
            padded[pad_len:] = feats
            X_chunks.append(padded[None, :, :])
            y_chunks.append(np.array([rul[-1]], dtype=np.float32))
            if cls is not None:
                y_cls_chunks.append(np.array([cls[-1]], dtype=np.float32))
            unit_chunks.append(np.array([unit], dtype=np.int64))
            continue

        for end in range(window_size, n + 1, stride):
            start = end - window_size
            X_chunks.append(feats[start:end][None, :, :])
            y_chunks.append(np.array([rul[end - 1]], dtype=np.float32))
            if cls is not None:
                y_cls_chunks.append(np.array([cls[end - 1]], dtype=np.float32))
            unit_chunks.append(np.array([unit], dtype=np.int64))

    X = np.concatenate(X_chunks, axis=0) if X_chunks else np.zeros((0, window_size, n_feat), dtype=np.float32)
    y = np.concatenate(y_chunks, axis=0) if y_chunks else np.zeros((0,), dtype=np.float32)
    y_cls = (
        np.concatenate(y_cls_chunks, axis=0) if y_cls_chunks else None
    )
    units = np.concatenate(unit_chunks, axis=0) if unit_chunks else np.zeros((0,), dtype=np.int64)
    return X, y, y_cls, units


def last_window_per_unit(
    df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int,
    target_col: str = "RUL",
    classification_col: str | None = None,
    pad_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Take the last ``window_size`` cycles of each unit (used at test time)."""
    X_chunks, y_chunks, y_cls_chunks, unit_chunks = [], [], [], []
    n_feat = len(feature_cols)
    for unit, sub in df.groupby("unit", sort=True):
        sub = sub.sort_values("cycle")
        feats = sub[feature_cols].to_numpy(dtype=np.float32)
        rul = sub[target_col].to_numpy(dtype=np.float32)
        cls = (
            sub[classification_col].to_numpy(dtype=np.float32)
            if classification_col is not None
            else None
        )
        n = len(sub)
        if n < window_size:
            window = np.full((window_size, n_feat), pad_value, dtype=np.float32)
            window[-n:] = feats
        else:
            window = feats[-window_size:]
        X_chunks.append(window[None, :, :])
        y_chunks.append(np.array([rul[-1]], dtype=np.float32))
        if cls is not None:
            y_cls_chunks.append(np.array([cls[-1]], dtype=np.float32))
        unit_chunks.append(np.array([unit], dtype=np.int64))
    X = np.concatenate(X_chunks, axis=0)
    y = np.concatenate(y_chunks, axis=0)
    y_cls = np.concatenate(y_cls_chunks, axis=0) if y_cls_chunks else None
    units = np.concatenate(unit_chunks, axis=0)
    return X, y, y_cls, units

"""Lightweight smoke tests for the data pipeline.

Run with ``pytest`` from the project root after the venv is activated.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.data import (  # noqa: E402
    add_failure_label,
    add_train_rul,
    build_sequences,
    last_window_per_unit,
)
from pdm.evaluate import (  # noqa: E402
    classification_metrics,
    nasa_score,
    regression_metrics,
)


def _fake_subset(n_units: int = 4, max_cycle: int = 50, n_features: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for u in range(1, n_units + 1):
        cycles = rng.integers(20, max_cycle, size=1)[0]
        for c in range(1, cycles + 1):
            row = {"unit": u, "cycle": c}
            for f in range(n_features):
                row[f"sensor_{f+1}"] = rng.normal()
            rows.append(row)
    return pd.DataFrame(rows)


def test_add_train_rul_caps():
    df = _fake_subset()
    df = add_train_rul(df, cap=10)
    assert df["RUL"].max() <= 10
    assert (df.groupby("unit")["RUL"].min() == 0).all()


def test_add_failure_label():
    df = _fake_subset()
    df = add_train_rul(df, cap=20)
    df = add_failure_label(df, horizon=5)
    assert df["fail_in_5"].isin([0, 1]).all()
    assert df.loc[df["RUL"] <= 5, "fail_in_5"].eq(1).all()


def test_build_sequences_shape():
    df = _fake_subset()
    df = add_train_rul(df, cap=15)
    df = add_failure_label(df, horizon=5)
    feat_cols = [c for c in df.columns if c.startswith("sensor_")]
    X, y, y_cls, units = build_sequences(
        df, feat_cols, window_size=10, stride=2,
        target_col="RUL", classification_col="fail_in_5",
    )
    assert X.shape[1:] == (10, len(feat_cols))
    assert len(X) == len(y) == len(y_cls) == len(units)


def test_last_window_per_unit():
    df = _fake_subset()
    df = add_train_rul(df, cap=15)
    feat_cols = [c for c in df.columns if c.startswith("sensor_")]
    X, y, _, units = last_window_per_unit(df, feat_cols, window_size=8, target_col="RUL")
    assert len(np.unique(units)) == len(units) == 4
    assert X.shape == (4, 8, len(feat_cols))


def test_nasa_score_asymmetry():
    y_true = np.array([10.0])
    early = nasa_score(y_true, np.array([5.0]))
    late = nasa_score(y_true, np.array([15.0]))
    assert late > early > 0


def test_metrics_basic():
    rng = np.random.default_rng(0)
    y = rng.normal(size=128)
    pred = y + rng.normal(scale=0.1, size=128)
    m = regression_metrics(y, pred)
    assert m["rmse"] > 0 and m["r2"] > 0.9

    yc = (y > 0).astype(int)
    pc = (pred > 0).astype(int)
    cm = classification_metrics(yc, pc, pred)
    assert 0.0 <= cm["accuracy"] <= 1.0

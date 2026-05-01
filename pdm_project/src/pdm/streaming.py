"""Real-time monitoring prototype.

This module simulates a streaming sensor source by replaying a C-MAPSS
trajectory cycle-by-cycle. For each cycle, it:

1. Maintains a rolling buffer of the most recent ``window_size`` cycles.
2. Once the buffer is warm, runs the trained model to obtain a predicted RUL.
3. Generates a maintenance alert if either:
     a) ``predicted_RUL <= rul_alert_threshold``, OR
     b) An auxiliary classifier reports failure-probability above a threshold.

The output is a structured event log that downstream systems (e.g. CMMS)
could subscribe to. A simple stdout printer is provided for demos.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------------------
# Stream simulator
# ---------------------------------------------------------------------------


def stream_dataframe(
    df: pd.DataFrame,
    feature_cols: list[str],
    unit: int,
    delay_s: float = 0.0,
) -> Iterator[dict]:
    """Yield one cycle of a single engine at a time."""
    sub = df[df["unit"] == unit].sort_values("cycle")
    for _, row in sub.iterrows():
        if delay_s > 0:
            time.sleep(delay_s)
        yield {
            "unit": int(row["unit"]),
            "cycle": int(row["cycle"]),
            "features": row[feature_cols].to_numpy(dtype=np.float32),
            "true_rul": float(row.get("RUL", np.nan)),
        }


# ---------------------------------------------------------------------------
# Inference engine
# ---------------------------------------------------------------------------


@dataclass
class AlertEvent:
    unit: int
    cycle: int
    predicted_rul: float
    fail_probability: float | None
    threshold_rul: float
    alert: bool
    reason: str
    true_rul: float | None = None


@dataclass
class StreamMonitor:
    """Online predictor that processes one cycle at a time."""

    feature_cols: list[str]
    window_size: int
    rul_model: Callable[[np.ndarray], float]
    fail_classifier: Callable[[np.ndarray], float] | None = None
    rul_alert_threshold: float = 25.0
    prob_alert_threshold: float = 0.5
    warmup_cycles: int = 30
    buffer: deque = field(default_factory=lambda: deque(maxlen=0))

    def __post_init__(self) -> None:
        self.buffer = deque(maxlen=self.window_size)
        self._last_alerted_unit: int | None = None
        self._cycles_seen: int = 0
        self._current_unit: int | None = None

    def reset(self) -> None:
        self.buffer.clear()
        self._cycles_seen = 0
        self._current_unit = None

    def _switch_unit(self, unit: int) -> None:
        if self._current_unit != unit:
            self.reset()
            self._current_unit = unit

    def _window_array(self) -> np.ndarray | None:
        if len(self.buffer) < self.window_size:
            return None
        return np.stack(list(self.buffer), axis=0)[None, :, :]

    def step(self, sample: dict) -> AlertEvent | None:
        """Process one streaming sample. Returns an event when prediction available."""
        unit = sample["unit"]
        cycle = sample["cycle"]
        self._switch_unit(unit)
        self.buffer.append(sample["features"].astype(np.float32))
        self._cycles_seen += 1

        if self._cycles_seen < self.warmup_cycles:
            return None

        win = self._window_array()
        if win is None:
            return None

        rul_pred = float(self.rul_model(win))

        prob = None
        if self.fail_classifier is not None:
            prob = float(self.fail_classifier(win))

        alert = False
        reasons: list[str] = []
        if rul_pred <= self.rul_alert_threshold:
            alert = True
            reasons.append(f"RUL<={self.rul_alert_threshold:.0f}")
        if prob is not None and prob >= self.prob_alert_threshold:
            alert = True
            reasons.append(f"P(fail)>={self.prob_alert_threshold:.2f}")

        return AlertEvent(
            unit=unit,
            cycle=cycle,
            predicted_rul=rul_pred,
            fail_probability=prob,
            threshold_rul=self.rul_alert_threshold,
            alert=alert,
            reason=";".join(reasons) if reasons else "ok",
            true_rul=sample.get("true_rul"),
        )


# ---------------------------------------------------------------------------
# Convenience callables
# ---------------------------------------------------------------------------


def torch_rul_caller(model: torch.nn.Module) -> Callable[[np.ndarray], float]:
    model.eval()
    device = next(model.parameters()).device

    def _call(window: np.ndarray) -> float:
        with torch.no_grad():
            x = torch.from_numpy(window.astype(np.float32)).to(device)
            return float(model(x).cpu().numpy().squeeze())

    return _call


def sklearn_classifier_caller(scaler, classifier, flatten: bool = True) -> Callable[[np.ndarray], float]:
    def _call(window: np.ndarray) -> float:
        x = window.reshape(1, -1) if flatten else window
        return float(classifier.predict_proba(scaler.transform(x))[0, 1])

    return _call


def run_demo(
    monitor: StreamMonitor,
    samples: Iterable[dict],
    print_each: bool = True,
    max_events: int | None = None,
) -> list[AlertEvent]:
    events: list[AlertEvent] = []
    for sample in samples:
        ev = monitor.step(sample)
        if ev is not None:
            events.append(ev)
            if print_each:
                marker = "ALERT" if ev.alert else "ok"
                print(
                    f"[unit={ev.unit:>3} cycle={ev.cycle:>4}] "
                    f"pred_RUL={ev.predicted_rul:6.1f}  true_RUL={ev.true_rul:6.1f}  "
                    f"P(fail)={'-' if ev.fail_probability is None else f'{ev.fail_probability:.2f}'}  "
                    f"-> {marker} ({ev.reason})"
                )
            if max_events is not None and len(events) >= max_events:
                break
    return events

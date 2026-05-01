"""Phase IV step 2: end-to-end streaming inference demo.

Replays a single test trajectory cycle-by-cycle through the best deep model
to demonstrate online RUL prediction and alerting.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import logging
import pickle
from pathlib import Path

from pdm.streaming import (
    StreamMonitor,
    run_demo,
    stream_dataframe,
    torch_rul_caller,
)
from pdm.training import load_torch_regressor
from pdm.utils import load_config, save_json, setup_logging

log = logging.getLogger("stream")


def best_deep_model_for(subset: str, results: dict) -> str:
    """Pick the deep model with the lowest test RMSE for this subset."""
    candidates = [k for k in ("cnn1d", "lstm", "gru") if k in results.get(subset, {})]
    if not candidates:
        return "cnn1d"
    return min(candidates, key=lambda k: results[subset][k]["rmse"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--unit", type=int, default=1)
    parser.add_argument("--model", default=None,
                        help="Override automatic best-model selection (cnn1d|lstm|gru)")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--no-print", action="store_true")
    parser.add_argument("--save", default="reports/stream_events.json")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config()
    proc_dir = Path(cfg["data"]["processed_dir"])
    models_dir = Path(cfg["output"]["models_dir"])

    with open(proc_dir / f"{args.subset}.pkl", "rb") as fh:
        subset = pickle.load(fh)

    results_path = Path(cfg["output"]["reports_dir"]) / "results.json"
    results = {}
    if results_path.exists():
        with open(results_path) as fh:
            results = json.load(fh)

    model_key = args.model or best_deep_model_for(args.subset, results)
    model_path = models_dir / f"{model_key}_{args.subset}.pt"
    log.info("Using deep model %s", model_path)
    model = load_torch_regressor(model_path)

    monitor = StreamMonitor(
        feature_cols=subset.feature_cols,
        window_size=cfg["windowing"]["window_size"],
        rul_model=torch_rul_caller(model),
        rul_alert_threshold=cfg["streaming"]["rul_alert_threshold"],
        prob_alert_threshold=cfg["streaming"]["prob_alert_threshold"],
        warmup_cycles=cfg["streaming"]["warmup_cycles"],
    )

    samples = stream_dataframe(subset.test, subset.feature_cols, unit=args.unit)
    events = run_demo(monitor, samples, print_each=not args.no_print, max_events=args.max_events)

    save_json(args.save, [e.__dict__ for e in events])
    log.info("Captured %d events for unit %d (saved to %s)", len(events), args.unit, args.save)

    n_alerts = sum(1 for e in events if e.alert)
    if n_alerts:
        first_alert = next(e for e in events if e.alert)
        log.info("First alert at cycle %d with predicted RUL %.1f (true RUL %.1f)",
                 first_alert.cycle, first_alert.predicted_rul, first_alert.true_rul or float("nan"))
    else:
        log.info("No alert raised for unit %d during this trajectory", args.unit)


if __name__ == "__main__":
    main()

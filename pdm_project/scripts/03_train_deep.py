"""Phase III: train CNN1D, LSTM and GRU models for RUL regression."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import logging
import pickle
from pathlib import Path

import numpy as np

from pdm.data import build_sequences, last_window_per_unit
from pdm.evaluate import alert_tradeoff, regression_metrics
from pdm.models import ModelSpec
from pdm.training import predict_torch_regressor, train_torch_regressor
from pdm.utils import ensure_dir, load_config, save_json, seed_everything, setup_logging

log = logging.getLogger("deep")


def split_train_val(X: np.ndarray, y: np.ndarray, units: np.ndarray, val_fraction: float, seed: int):
    """Hold out a fraction of *engine ids* (not random rows) for validation."""
    rng = np.random.default_rng(seed)
    unique_units = np.unique(units)
    rng.shuffle(unique_units)
    n_val = max(1, int(len(unique_units) * val_fraction))
    val_units = set(unique_units[:n_val])
    val_mask = np.isin(units, list(val_units))
    return X[~val_mask], y[~val_mask], X[val_mask], y[val_mask]


def main() -> None:
    setup_logging()
    cfg = load_config()
    seed_everything(cfg["seed"])

    proc_dir = Path(cfg["data"]["processed_dir"])
    models_dir = ensure_dir(cfg["output"]["models_dir"])
    horizon = cfg["data"]["failure_horizon"]
    window = cfg["windowing"]["window_size"]
    stride = cfg["windowing"]["stride"]
    train_cfg = cfg["training"]

    enabled = set(cfg["models"]["enabled"])
    deep_specs = []
    if "cnn1d" in enabled:
        deep_specs.append(ModelSpec("cnn1d", "cnn1d", cfg["models"]["cnn1d"]))
    if "lstm" in enabled:
        deep_specs.append(ModelSpec("lstm", "lstm", cfg["models"]["lstm"]))
    if "gru" in enabled:
        deep_specs.append(ModelSpec("gru", "gru", cfg["models"]["gru"]))

    if not deep_specs:
        log.warning("No deep models enabled; nothing to do.")
        return

    results: dict = {}
    for subset_name in cfg["data"]["subsets"]:
        with open(proc_dir / f"{subset_name}.pkl", "rb") as fh:
            subset = pickle.load(fh)
        log.info("=== %s ===", subset_name)
        cls_col = f"fail_in_{horizon}"

        X_tr_full, y_tr_full, _, units_tr = build_sequences(
            subset.train, subset.feature_cols, window_size=window, stride=stride,
            target_col="RUL", classification_col=cls_col,
        )
        X_te, y_te, _, _ = last_window_per_unit(
            subset.test, subset.feature_cols, window_size=window,
            target_col="RUL", classification_col=cls_col,
        )
        X_tr, y_tr, X_val, y_val = split_train_val(
            X_tr_full, y_tr_full, units_tr,
            val_fraction=train_cfg["val_fraction"], seed=cfg["seed"],
        )
        log.info("  windows: train=%d  val=%d  test=%d  features=%d",
                 len(X_tr), len(X_val), len(X_te), X_tr.shape[2])

        sub_results: dict = {}
        for spec in deep_specs:
            log.info("  ---- training %s on %s ----", spec.name, subset_name)
            save_path = models_dir / f"{spec.name}_{subset_name}.pt"
            model, history = train_torch_regressor(
                spec=spec,
                X_train=X_tr, y_train=y_tr,
                X_val=X_val, y_val=y_val,
                epochs=train_cfg["epochs"],
                batch_size=train_cfg["batch_size"],
                learning_rate=train_cfg["learning_rate"],
                weight_decay=train_cfg["weight_decay"],
                patience=train_cfg["patience"],
                save_path=save_path,
                progress=lambda m: log.info("    %s", m),
            )

            y_pred_test = predict_torch_regressor(model, X_te)
            metrics = regression_metrics(y_te, y_pred_test)
            tradeoff = alert_tradeoff(y_pred_test, y_te, horizon=horizon)
            log.info("  %s test -> %s", spec.name, metrics)

            sub_results[spec.name] = {
                "metrics": metrics,
                "best_epoch": history.best_epoch,
                "best_val_loss": history.best_val_loss,
                "history": {
                    "train_loss": history.train_loss,
                    "val_loss": history.val_loss,
                    "val_mae": history.val_mae,
                    "val_rmse": history.val_rmse,
                },
                "alert_tradeoff": [t.__dict__ for t in tradeoff],
            }
        results[subset_name] = sub_results

    save_json(Path(cfg["output"]["reports_dir"]) / "deep_results.json", results)
    log.info("Saved deep_results.json")


if __name__ == "__main__":
    main()

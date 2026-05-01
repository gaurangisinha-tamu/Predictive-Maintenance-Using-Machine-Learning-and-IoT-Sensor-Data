"""Phase II step 2: train classical baselines (logistic regression, Random Forest)."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import logging
import pickle
from pathlib import Path

import numpy as np

from pdm.evaluate import classification_metrics, regression_metrics
from pdm.features import last_row_per_unit, tabular_matrix
from pdm.training import (
    save_sklearn_model,
    train_logreg_classifier,
    train_random_forest_regressor,
)
from pdm.utils import ensure_dir, load_config, save_json, seed_everything, setup_logging

log = logging.getLogger("baselines")


def main() -> None:
    setup_logging()
    cfg = load_config()
    seed_everything(cfg["seed"])

    proc_dir = Path(cfg["data"]["processed_dir"])
    models_dir = ensure_dir(cfg["output"]["models_dir"])
    horizon = cfg["data"]["failure_horizon"]
    window = cfg["windowing"]["window_size"]

    results: dict = {}
    for subset_name in cfg["data"]["subsets"]:
        with open(proc_dir / f"{subset_name}.pkl", "rb") as fh:
            subset = pickle.load(fh)

        log.info("=== %s ===", subset_name)
        cls_col = f"fail_in_{horizon}"

        # ---- training matrix from all training cycles ----
        X_tr, y_rul_tr, y_cls_tr, _, feat_names = tabular_matrix(
            subset.train, subset.feature_cols, window=window,
            target_col="RUL", classification_col=cls_col,
        )
        # ---- test matrix: only the LAST row per engine (challenge-style) ----
        X_te, y_rul_te, y_cls_te, _, _ = last_row_per_unit(
            subset.test, subset.feature_cols, window=window,
            target_col="RUL", classification_col=cls_col,
        )

        log.info("  feature dim = %d", X_tr.shape[1])

        # ---------- Logistic regression (failure-within-horizon) ----------
        scaler, clf = train_logreg_classifier(X_tr, y_cls_tr.astype(np.int8))
        y_pred_cls = clf.predict(scaler.transform(X_te))
        y_prob_cls = clf.predict_proba(scaler.transform(X_te))[:, 1]
        cls_metrics = classification_metrics(y_cls_te.astype(np.int8), y_pred_cls, y_prob_cls)
        log.info("  LogReg  -> %s", cls_metrics)
        save_sklearn_model({"scaler": scaler, "clf": clf, "feature_names": feat_names},
                           models_dir / f"logreg_{subset_name}.joblib")

        # ---------- Random forest regressor (RUL) ----------
        rf = train_random_forest_regressor(X_tr, y_rul_tr, cfg["models"]["random_forest"])
        y_pred_rul = rf.predict(X_te)
        rf_metrics = regression_metrics(y_rul_te, y_pred_rul)
        log.info("  RF (RUL) -> %s", rf_metrics)
        save_sklearn_model({"model": rf, "feature_names": feat_names},
                           models_dir / f"rf_{subset_name}.joblib")

        results[subset_name] = {
            "logreg": cls_metrics,
            "random_forest": rf_metrics,
            "n_test_units": int(len(y_rul_te)),
            "feature_dim": int(X_tr.shape[1]),
        }

    save_json(Path(cfg["output"]["reports_dir"]) / "baseline_results.json", results)
    log.info("Saved baseline_results.json")


if __name__ == "__main__":
    main()

"""Phase II step 1: preprocess every C-MAPSS sub-dataset and persist to disk."""
from __future__ import annotations

import _bootstrap  # noqa: F401  (sets sys.path / cwd)
import logging
import pickle
from pathlib import Path

from pdm.data import preprocess_subset
from pdm.utils import ensure_dir, load_config, seed_everything, setup_logging

log = logging.getLogger("preprocess")


def main() -> None:
    setup_logging()
    cfg = load_config()
    seed_everything(cfg["seed"])

    raw_dir = Path(cfg["data"]["raw_dir"])
    proc_dir = ensure_dir(cfg["data"]["processed_dir"])

    for subset_name in cfg["data"]["subsets"]:
        log.info("Preprocessing %s", subset_name)
        use_per_cond = cfg["data"]["per_condition_norm"].get(subset_name, False)
        subset = preprocess_subset(
            name=subset_name,
            raw_dir=raw_dir,
            rul_cap=cfg["data"]["rul_cap"],
            failure_horizon=cfg["data"]["failure_horizon"],
            drop_constant_sensors=cfg["data"]["drop_constant_sensors"],
            use_per_condition_norm=use_per_cond,
        )
        out_path = proc_dir / f"{subset_name}.pkl"
        with open(out_path, "wb") as fh:
            pickle.dump(subset, fh)
        log.info(
            "  saved %s   train=%d cycles  test=%d cycles  features=%d",
            out_path, len(subset.train), len(subset.test), len(subset.feature_cols),
        )


if __name__ == "__main__":
    main()

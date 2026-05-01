"""Convenience entrypoint that runs the entire pipeline."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import importlib.util
import logging
import sys
from pathlib import Path

from pdm.utils import setup_logging


def _run_script(name: str) -> None:
    here = Path(__file__).resolve().parent
    path = here / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)


def main() -> None:
    setup_logging()
    log = logging.getLogger("pipeline")
    for step in (
        "01_preprocess.py",
        "02_train_baselines.py",
        "03_train_deep.py",
        "04_evaluate.py",
    ):
        log.info(">>>>>> %s <<<<<<", step)
        _run_script(step)
    log.info("Pipeline complete. See reports/ for outputs.")


if __name__ == "__main__":
    main()

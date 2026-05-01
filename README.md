# Predictive Maintenance with Machine Learning and IoT Sensor Data

End-to-end implementation of the Directed Studies project for Spring 2026 proposed by
**Gaurangi Sinha** under the supervision of **Prof. Duncan M. Walker**
(Texas A&M, Computer Science). The codebase delivers all five proposed
objectives:

1. **Survey** – `reports/literature_review.md`.
2. **Data collection** – downloads NASA's C-MAPSS turbofan dataset (FD001-FD004).
3. **Model development** – Logistic Regression, Random Forest, 1D-CNN,
   LSTM, GRU implementations.
4. **Evaluation** – accuracy/precision/recall/F1/ROC-AUC for failure
   classification, MAE/RMSE/R²/NASA-score for RUL regression, plus an
   alert-threshold/lead-time trade-off study.
5. **Extension** – a real-time monitoring prototype that streams test
   trajectories cycle-by-cycle, performs online inference, and emits
   maintenance alerts.

## Project layout

```
pdm_project/
├── configs/default.yaml       # All hyper-parameters
├── data/
│   ├── raw/                   # NASA C-MAPSS files (already populated)
│   └── processed/             # Pickled CMAPSSSubset bundles
├── docs/
├── models/                    # Saved sklearn .joblib + torch .pt artifacts
├── reports/
│   ├── literature_review.md
│   ├── final_report.md
│   ├── results.json
│   ├── metrics_tables.md
│   └── figures/               # Auto-generated plots
├── scripts/
│   ├── 01_preprocess.py
│   ├── 02_train_baselines.py
│   ├── 03_train_deep.py
│   ├── 04_evaluate.py
│   ├── 05_stream_demo.py
│   └── run_all.py
├── src/pdm/                   # Library code
│   ├── data.py
│   ├── features.py
│   ├── models.py
│   ├── training.py
│   ├── evaluate.py
│   ├── streaming.py
│   └── utils.py
├── tests/test_pipeline.py
├── requirements.txt
└── README.md
```

## Setup

```bash
# from the parent directory
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r pdm_project/requirements.txt
```

The C-MAPSS data files are already downloaded under
`pdm_project/data/raw/` (see the SHA-tracked NASA mirror cited in
`reports/literature_review.md`). To re-fetch:

```bash
cd pdm_project/data/raw
BASE="https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master"
for f in train_FD001.txt train_FD002.txt train_FD003.txt train_FD004.txt \
         test_FD001.txt  test_FD002.txt  test_FD003.txt  test_FD004.txt  \
         RUL_FD001.txt   RUL_FD002.txt   RUL_FD003.txt   RUL_FD004.txt   \
         readme.txt; do
    curl -sLo "$f" "$BASE/$f"
done
```

## Running the pipeline

```bash
cd pdm_project
source ../.venv/bin/activate

# Phase II: preprocess, then baselines
python scripts/01_preprocess.py
python scripts/02_train_baselines.py

# Phase III: deep models (CPU / Apple-M-series MPS / CUDA)
python scripts/03_train_deep.py

# Phase IV: aggregate, plot, and demo streaming
python scripts/04_evaluate.py
python scripts/05_stream_demo.py --subset FD001 --unit 24

# Or all at once:
python scripts/run_all.py
```

Configuration lives in `configs/default.yaml`. Important knobs:

* `data.rul_cap` – piece-wise linear cap (default 125)
* `data.failure_horizon` – classification horizon in cycles (default 30)
* `windowing.window_size` – sequence length (default 30)
* `models.enabled` – list of models to train

## Tests

```bash
cd pdm_project
source ../.venv/bin/activate
pip install pytest
pytest -q
```

## Outputs

After a full run the following files are populated:

* `models/{logreg,rf,cnn1d,lstm,gru}_FD00x.{joblib,pt}` – trained models.
* `reports/baseline_results.json`, `reports/deep_results.json` – per-model metrics.
* `reports/results.json` – aggregated summary.
* `reports/metrics_tables.md` – Markdown tables for the final report.
* `reports/figures/{rmse,mae,nasa_score,curves,alerts}_*.png` – plots.
* `reports/stream_events.json` – streaming-demo event log.
* `reports/final_report.md` – narrative report.

## Citation of the dataset

> A. Saxena, K. Goebel, D. Simon, and N. Eklund, *Damage Propagation
> Modeling for Aircraft Engine Run-to-Failure Simulation*, in Proceedings
> of the 1st International Conference on Prognostics and Health
> Management (PHM08), Denver, CO, October 2008.

"""Predictive Maintenance package.

Modules:
- data: load and preprocess the NASA C-MAPSS turbofan dataset.
- features: feature engineering helpers.
- models: classical and deep model definitions.
- training: training loops for sklearn and PyTorch models.
- evaluate: evaluation metrics (classification, regression, NASA score).
- streaming: real-time monitoring prototype.
- utils: shared helpers (config, seeding, IO).
"""

__all__ = [
    "data",
    "features",
    "models",
    "training",
    "evaluate",
    "streaming",
    "utils",
]

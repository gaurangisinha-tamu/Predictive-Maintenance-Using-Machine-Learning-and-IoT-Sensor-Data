"""Training loops for both classical and deep models."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .models import ModelSpec, build_torch_model

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Classical wrappers
# ---------------------------------------------------------------------------


def train_logreg_classifier(
    X_train: np.ndarray, y_train: np.ndarray, max_iter: int = 1000
) -> tuple[StandardScaler, LogisticRegression]:
    """Train a logistic regression classifier for failure-within-N-cycles."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_train)
    clf = LogisticRegression(
        max_iter=max_iter,
        class_weight="balanced",
        n_jobs=-1,
        solver="lbfgs",
    )
    clf.fit(Xs, y_train.astype(np.int8))
    return scaler, clf


def train_random_forest_regressor(
    X_train: np.ndarray, y_train: np.ndarray, params: dict
) -> RandomForestRegressor:
    rf = RandomForestRegressor(**params, random_state=0)
    rf.fit(X_train, y_train)
    return rf


# ---------------------------------------------------------------------------
# Deep training
# ---------------------------------------------------------------------------


@dataclass
class TrainHistory:
    train_loss: list[float]
    val_loss: list[float]
    val_mae: list[float]
    val_rmse: list[float]
    best_epoch: int
    best_val_loss: float


def _to_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(X.astype(np.float32)),
        torch.from_numpy(y.astype(np.float32)),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_torch_regressor(
    spec: ModelSpec,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    save_path: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[nn.Module, TrainHistory]:
    """Generic training loop with early stopping on validation MSE."""
    device = _device()
    n_features = X_train.shape[2]
    window = X_train.shape[1]
    model = build_torch_model(spec, n_features=n_features, window=window).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    train_loader = _to_loader(X_train, y_train, batch_size, shuffle=True)
    val_loader = _to_loader(X_val, y_val, batch_size, shuffle=False)

    best_val = math.inf
    best_state: dict | None = None
    bad_epochs = 0
    history = TrainHistory([], [], [], [], 0, math.inf)

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: list[float] = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            train_losses.append(loss.item())
        train_loss = float(np.mean(train_losses))

        model.eval()
        val_losses: list[float] = []
        preds_all, ys_all = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_losses.append(loss_fn(pred, yb).item())
                preds_all.append(pred.cpu().numpy())
                ys_all.append(yb.cpu().numpy())
        preds = np.concatenate(preds_all) if preds_all else np.zeros(0)
        ys = np.concatenate(ys_all) if ys_all else np.zeros(0)
        val_loss = float(np.mean(val_losses)) if val_losses else math.inf
        val_mae = float(np.mean(np.abs(preds - ys))) if preds.size else math.inf
        val_rmse = float(np.sqrt(np.mean((preds - ys) ** 2))) if preds.size else math.inf

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.val_mae.append(val_mae)
        history.val_rmse.append(val_rmse)

        msg = (
            f"[{spec.name}] epoch {epoch:03d}  "
            f"train={train_loss:.3f}  val={val_loss:.3f}  "
            f"mae={val_mae:.2f}  rmse={val_rmse:.2f}"
        )
        if progress:
            progress(msg)
        else:
            log.info(msg)

        if val_loss < best_val - 1e-3:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.best_epoch = epoch
            history.best_val_loss = val_loss
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if progress:
                    progress(f"[{spec.name}] early stop at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "spec": spec.__dict__,
                    "n_features": n_features, "window": window}, save_path)
    return model, history


def predict_torch_regressor(
    model: nn.Module, X: np.ndarray, batch_size: int = 512
) -> np.ndarray:
    device = _device()
    model.eval().to(device)
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size].astype(np.float32)).to(device)
            preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds, axis=0) if preds else np.zeros(0)


def load_torch_regressor(path: str | Path) -> nn.Module:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    spec = ModelSpec(**blob["spec"])
    model = build_torch_model(spec, n_features=blob["n_features"], window=blob["window"])
    model.load_state_dict(blob["state_dict"])
    return model


def save_sklearn_model(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_sklearn_model(path: str | Path):
    return joblib.load(path)

"""Training loop, deterministic seeding, callbacks, and model checkpointing (PyTorch)."""

from __future__ import annotations

import copy
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import ModelConfig
from model import BiLSTMForecaster, UnidirectionalLSTMForecaster, count_parameters

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Trained model, best validation loss, and per-epoch history."""

    model: nn.Module
    model_name: str
    best_val_loss: float
    best_epoch: int
    train_losses: list[float]
    val_losses: list[float]
    learning_rates: list[float]
    checkpoint_path: Path


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select CUDA GPU if available, otherwise CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using compute device: %s", device)
    return device


def build_model(
    model_type: Literal["bilstm", "lstm"],
    input_size: int,
    num_horizons: int,
    cfg: ModelConfig,
) -> nn.Module:
    """Instantiate BiLSTM or Unidirectional LSTM baseline with shared hyperparameters."""
    kwargs = dict(
        input_size=input_size,
        num_horizons=num_horizons,
        lstm1_units=cfg.lstm1_units,
        lstm2_units=cfg.lstm2_units,
        dense_units=cfg.dense_units,
        dropout=cfg.dropout,
    )
    if model_type == "bilstm":
        return BiLSTMForecaster(**kwargs)
    if model_type == "lstm":
        return UnidirectionalLSTMForecaster(**kwargs)
    raise ValueError(f"Unknown model_type={model_type!r}. Choose 'bilstm' or 'lstm'.")


def train_model(
    model_type: Literal["bilstm", "lstm"],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: ModelConfig,
    output_dir: str | Path,
    seed: int = 42,
) -> TrainingResult:
    """Train a PyTorch forecaster with Adam, MSE loss, ReduceLROnPlateau, and EarlyStopping.

    Args:
        model_type: Either ``"bilstm"`` or ``"lstm"`` (unidirectional baseline).
        X_train: Scaled training inputs, shape ``(n_train, window_size, n_features)``.
        y_train: Scaled training targets, shape ``(n_train, n_horizons)``.
        X_val: Scaled validation inputs.
        y_val: Scaled validation targets.
        cfg: Model and training hyperparameters.
        output_dir: Directory for saving checkpoint weights and training history JSON.
        seed: Random seed for reproducibility.

    Returns:
        ``TrainingResult`` containing best-epoch restored model and loss history.
    """
    assert np.isfinite(X_train).all() and np.isfinite(y_train).all(), "Training data has NaN/Inf."
    assert np.isfinite(X_val).all() and np.isfinite(y_val).all(), "Validation data has NaN/Inf."
    assert X_train.ndim == 3 and y_train.ndim == 2, (
        f"Expected 3D X and 2D y, got X={X_train.shape}, y={y_train.shape}."
    )

    set_seed(seed)
    device = get_device()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    input_size = int(X_train.shape[2])
    num_horizons = int(y_train.shape[1])
    model = build_model(model_type, input_size, num_horizons, cfg).to(device)
    model_label = "BiLSTM" if model_type == "bilstm" else "UniLSTM"
    logger.info(
        "Training %s | params=%d | input_size=%d | horizons=%d | batch=%d | lr=%.1e",
        model_label,
        count_parameters(model),
        input_size,
        num_horizons,
        cfg.batch_size,
        cfg.learning_rate,
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=cfg.batch_size,
        shuffle=True,  # Safe: individual supervised windows are already split chronologically.
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.lr_scheduler_factor,
        patience=cfg.lr_scheduler_patience,
        min_lr=cfg.min_lr,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    best_state = copy.deepcopy(model.state_dict())

    train_losses: list[float] = []
    val_losses: list[float] = []
    learning_rates: list[float] = []

    for epoch in range(1, cfg.max_epochs + 1):
        # --- Train phase ---
        model.train()
        running_train = 0.0
        n_train_batches = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()
            running_train += float(loss.item()) * len(xb)
            n_train_batches += len(xb)

        epoch_train_loss = running_train / max(1, n_train_batches)

        # --- Validation phase ---
        model.eval()
        running_val = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                preds = model(xb)
                loss = criterion(preds, yb)
                running_val += float(loss.item()) * len(xb)
                n_val_batches += len(xb)

        epoch_val_loss = running_val / max(1, n_val_batches)
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(epoch_val_loss)

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        learning_rates.append(current_lr)

        if epoch_val_loss < best_val_loss - 1e-7:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or epochs_no_improve == 0:
            logger.info(
                "[%s] Epoch %03d/%03d | train_mse=%.6f | val_mse=%.6f | lr=%.2e | best=%.6f@%d",
                model_label,
                epoch,
                cfg.max_epochs,
                epoch_train_loss,
                epoch_val_loss,
                current_lr,
                best_val_loss,
                best_epoch,
            )

        if epochs_no_improve >= cfg.early_stopping_patience:
            logger.info(
                "[%s] Early stopping triggered at epoch %d (best val_mse=%.6f at epoch %d).",
                model_label,
                epoch,
                best_val_loss,
                best_epoch,
            )
            break

    # Restore best checkpoint weights and save artifact.
    model.load_state_dict(best_state)
    checkpoint_path = out / f"{model_type}_model.pt"
    torch.save(
        {
            "model_type": model_type,
            "state_dict": best_state,
            "input_size": input_size,
            "num_horizons": num_horizons,
            "model_config": cfg.__dict__,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        },
        checkpoint_path,
    )

    history_path = out / f"{model_type}_history.json"
    history_path.write_text(
        json.dumps(
            {
                "model_type": model_type,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "train_losses": train_losses,
                "val_losses": val_losses,
                "learning_rates": learning_rates,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("[%s] Saved checkpoint to %s.", model_label, checkpoint_path)

    return TrainingResult(
        model=model,
        model_name=model_label,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
        train_losses=train_losses,
        val_losses=val_losses,
        learning_rates=learning_rates,
        checkpoint_path=checkpoint_path,
    )


def predict_batches(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    """Run batched inference in eval mode and return NumPy predictions."""
    device = next(model.parameters()).device
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=batch_size, shuffle=False)
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for (xb,) in loader:
            preds = model(xb.to(device)).cpu().numpy()
            outputs.append(preds)
    return np.concatenate(outputs, axis=0)

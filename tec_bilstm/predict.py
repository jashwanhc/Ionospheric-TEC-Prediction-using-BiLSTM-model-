"""Real-time GNSS inference module and CLI for loading saved BiLSTM checkpoints."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Union

import numpy as np
import torch

from config import FEATURE_COLUMNS, PipelineConfig
from model import BiLSTMForecaster, UnidirectionalLSTMForecaster
from preprocessing import load_scalers

logger = logging.getLogger(__name__)


def _load_checkpoint(
    model_dir: Path,
    model_type: str,
    device: torch.device,
) -> tuple[torch.nn.Module, PipelineConfig]:
    """Load saved PyTorch model weights and PipelineConfig from ``model_dir``."""
    cfg_path = model_dir / "config.json"
    ckpt_path = model_dir / f"{model_type}_model.pt"

    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing saved config file: {cfg_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing saved model checkpoint: {ckpt_path}")

    cfg = PipelineConfig.load(cfg_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ckpt["model_config"]

    cls = BiLSTMForecaster if model_type == "bilstm" else UnidirectionalLSTMForecaster
    model = cls(
        input_size=int(ckpt["input_size"]),
        num_horizons=int(ckpt["num_horizons"]),
        lstm1_units=int(mcfg["lstm1_units"]),
        lstm2_units=int(mcfg["lstm2_units"]),
        dense_units=int(mcfg["dense_units"]),
        dropout=float(mcfg["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, cfg


def predict(
    input_window: Union[np.ndarray, list],
    model_dir: str | Path = "outputs",
    model_type: str = "bilstm",
    is_scaled: bool = False,
) -> dict[str, float] | list[dict[str, float]]:
    """Forecast future vertical TEC (TECU) from a recent historical window.

    Suitable for real-time GNSS single-frequency ionospheric delay correction pipelines.

    Args:
        input_window: Raw (or pre-scaled) feature matrix of shape
            ``(window_size, n_features)`` for a single forecast or
            ``(batch, window_size, n_features)`` for batch inference.
            Feature order must match ``config.FEATURE_COLUMNS``:
            ``[tec, kp, dst, f107, hour_sin, hour_cos, doy_sin, doy_cos]``.
        model_dir: Directory containing ``bilstm_model.pt``, ``config.json``,
            ``feature_scaler.joblib``, and ``target_scaler.joblib``.
        model_type: ``"bilstm"`` (default) or ``"lstm"``.
        is_scaled: Set ``True`` if ``input_window`` has already been transformed
            with the saved feature scaler.

    Returns:
        Dictionary mapping horizon label (e.g. ``"1h"``, ``"3h"``, ``"6h"``) to
        predicted vertical TEC in TECU for a single window, or a list of such
        dictionaries when a 3D batch is supplied.
    """
    arr = np.asarray(input_window, dtype=np.float64)
    if arr.ndim == 2:
        single = True
        arr = arr[None, :, :]
    elif arr.ndim == 3:
        single = False
    else:
        raise ValueError(
            f"input_window must be 2D (window, features) or 3D (batch, window, features), "
            f"got shape {arr.shape}."
        )

    if not np.isfinite(arr).all():
        raise ValueError("input_window contains NaN or Inf values.")

    out_dir = Path(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = _load_checkpoint(out_dir, model_type, device)
    feature_scaler, target_scaler = load_scalers(out_dir)

    expected_w = cfg.preprocessing.window_size
    expected_f = len(FEATURE_COLUMNS)
    if arr.shape[1] != expected_w or arr.shape[2] != expected_f:
        raise ValueError(
            f"Expected window shape (*, {expected_w}, {expected_f}), got {arr.shape}."
        )

    batch, seq_len, n_feat = arr.shape
    if is_scaled:
        x_scaled = arr.astype(np.float32)
    else:
        x_flat = arr.reshape(-1, n_feat)
        x_scaled = feature_scaler.transform(x_flat).reshape(batch, seq_len, n_feat).astype(np.float32)

    with torch.no_grad():
        pred_scaled = model(torch.from_numpy(x_scaled).to(device)).cpu().numpy()

    pred_tecu = target_scaler.inverse_transform(pred_scaled)
    horizons = cfg.preprocessing.horizons
    results = [
        {f"{h}h": float(pred_tecu[i, j]) for j, h in enumerate(horizons)}
        for i in range(batch)
    ]
    return results[0] if single else results


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run real-time TEC forecast from a saved BiLSTM checkpoint."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to a .npy or .json file holding shape (window, 8) or (batch, window, 8).",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="outputs",
        help="Directory with saved checkpoint, scalers, and config.json.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["bilstm", "lstm"],
        default="bilstm",
    )
    parser.add_argument(
        "--is-scaled",
        action="store_true",
        help="Indicate that the input tensor is already normalized.",
    )
    return parser


def main() -> None:
    """CLI entrypoint for single-window or batch TEC forecasting."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    args = _build_cli_parser().parse_args()
    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    if in_path.suffix.lower() == ".npy":
        data = np.load(in_path)
    elif in_path.suffix.lower() == ".json":
        data = json.loads(in_path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported input format {in_path.suffix!r}. Use .npy or .json.")

    forecast = predict(
        data,
        model_dir=args.model_dir,
        model_type=args.model_type,
        is_scaled=args.is_scaled,
    )
    logger.info("TEC forecast (TECU): %s", json.dumps(forecast, indent=2))


if __name__ == "__main__":
    main()

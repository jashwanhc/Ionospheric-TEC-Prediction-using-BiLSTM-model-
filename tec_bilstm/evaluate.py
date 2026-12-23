"""Evaluation metrics, geomagnetic condition breakdown, baseline comparisons, and plots."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")  # Headless backend safe for servers and CI.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PipelineConfig
from model import climatology_baseline, persistence_baseline
from preprocessing import SupervisedSplits
from train import TrainingResult

logger = logging.getLogger(__name__)

CONDITIONS: tuple[str, ...] = ("All", "Quiet", "Moderate", "Disturbed")


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_tec_for_mape: float = 1.0,
) -> dict[str, float]:
    """Compute RMSE, MAE, MAPE (%), and Pearson correlation r.

    MAPE excludes observations where ``|y_true| < min_tec_for_mape`` (default 1.0 TECU)
    to prevent numerical blow-up around near-zero nighttime TEC values.

    Args:
        y_true: Observed vertical TEC values (TECU).
        y_pred: Predicted vertical TEC values (TECU).
        min_tec_for_mape: Lower magnitude threshold (TECU) for MAPE denominator inclusion.

    Returns:
        Dictionary with keys ``rmse``, ``mae``, ``mape``, ``pearson_r``, ``n``, ``n_mape``.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}.")
    n = int(yt.size)
    if n == 0:
        return {
            "n": 0,
            "n_mape": 0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "mape": float("nan"),
            "pearson_r": float("nan"),
        }

    err = yp - yt
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))

    valid_mape = np.abs(yt) >= min_tec_for_mape
    n_mape = int(np.sum(valid_mape))
    if n_mape > 0:
        mape = float(np.mean(np.abs((yp[valid_mape] - yt[valid_mape]) / yt[valid_mape])) * 100.0)
    else:
        mape = float("nan")

    if n >= 2 and np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        pearson_r = float(np.corrcoef(yt, yp)[0, 1])
    else:
        pearson_r = float("nan")

    return {
        "n": n,
        "n_mape": n_mape,
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "pearson_r": pearson_r,
    }


def evaluate_all_models(
    splits: SupervisedSplits,
    model_predictions_tecu: Mapping[str, np.ndarray],
    cfg: PipelineConfig,
    is_synthetic: bool = False,
) -> pd.DataFrame:
    """Compute per-model, per-horizon, per-condition metrics on the held-out test set.

    Includes Persistence and 27-day causal Climatology baselines automatically.
    """
    horizons = cfg.preprocessing.horizons
    n_horizons = len(horizons)
    y_true_tecu = splits.target_scaler.inverse_transform(splits.y_test)

    all_preds: dict[str, np.ndarray] = dict(model_predictions_tecu)
    all_preds["Persistence"] = persistence_baseline(splits.last_tec_test, n_horizons)
    all_preds["Climatology-27d"] = climatology_baseline(splits.clim_tec_test, n_horizons)

    rows: list[dict] = []
    for model_name, pred_tecu in all_preds.items():
        if pred_tecu.shape != y_true_tecu.shape:
            raise ValueError(
                f"Prediction shape mismatch for {model_name}: "
                f"{pred_tecu.shape} != {y_true_tecu.shape}."
            )
        for h_idx, h in enumerate(horizons):
            for cond in CONDITIONS:
                mask = (
                    np.ones(len(splits.cond_test), dtype=bool)
                    if cond == "All"
                    else (splits.cond_test == cond)
                )
                m = compute_metrics(
                    y_true_tecu[mask, h_idx],
                    pred_tecu[mask, h_idx],
                    min_tec_for_mape=cfg.preprocessing.min_tec_for_mape,
                )
                rows.append(
                    {
                        "data_source": "SYNTHETIC" if is_synthetic else "REAL_IONEX_OMNI",
                        "model": model_name,
                        "horizon_h": h,
                        "condition": cond,
                        "n_samples": m["n"],
                        "n_mape": m["n_mape"],
                        "rmse_tecu": round(m["rmse"], 4),
                        "mae_tecu": round(m["mae"], 4),
                        "mape_pct": round(m["mape"], 3),
                        "pearson_r": round(m["pearson_r"], 4),
                    }
                )

    return pd.DataFrame(rows)


def metrics_to_markdown(df: pd.DataFrame, min_tec_for_mape: float, is_synthetic: bool) -> str:
    """Format evaluation metrics DataFrame as a clean Markdown table."""
    tag = "SYNTHETIC" if is_synthetic else "REAL IONEX/OMNI2"
    lines = [
        f"# Evaluation Metrics ({tag})",
        "",
        f"MAPE excludes observations with `|TEC| < {min_tec_for_mape:.1f} TECU`.",
        "",
        "| Model | Horizon (h) | Condition | N | RMSE (TECU) | MAE (TECU) | MAPE (%) | Pearson r |",
        "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['model']} | +{int(row['horizon_h'])}h | {row['condition']} | "
            f"{int(row['n_samples'])} | {row['rmse_tecu']:.3f} | {row['mae_tecu']:.3f} | "
            f"{row['mape_pct']:.2f}% | {row['pearson_r']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def save_metrics_reports(
    metrics_df: pd.DataFrame,
    output_dir: str | Path,
    min_tec_for_mape: float,
    is_synthetic: bool,
) -> tuple[Path, Path]:
    """Write metrics CSV and formatted Markdown summary to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "metrics.csv"
    md_path = out / "metrics.md"
    metrics_df.to_csv(csv_path, index=False)
    md_text = metrics_to_markdown(metrics_df, min_tec_for_mape, is_synthetic)
    md_path.write_text(md_text, encoding="utf-8")
    logger.info("Saved evaluation tables to %s and %s.", csv_path, md_path)
    return csv_path, md_path


def plot_loss_curves(
    results: list[TrainingResult],
    output_path: str | Path,
    is_synthetic: bool = False,
) -> Path:
    """Plot training and validation MSE loss curves for trained neural models."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    palette = {"BiLSTM": "#1d4ed8", "UniLSTM": "#475569"}
    for res in results:
        epochs = np.arange(1, len(res.train_losses) + 1)
        color = palette.get(res.model_name, "#0f172a")
        ax.plot(epochs, res.train_losses, color=color, linewidth=2.0, label=f"{res.model_name} train")
        ax.plot(
            epochs,
            res.val_losses,
            color=color,
            linewidth=1.8,
            linestyle="--",
            label=f"{res.model_name} val (best @ {res.best_epoch})",
        )

    suffix = " [SYNTHETIC]" if is_synthetic else ""
    ax.set_title(f"Training and Validation Loss Curves{suffix}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (scaled TEC)")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(frameon=False)
    fig.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target)
    plt.close(fig)
    logger.info("Saved loss curve plot to %s.", target)
    return target


def _find_contiguous_window(
    timestamps: pd.DatetimeIndex,
    mask: np.ndarray,
    window_hours: int = 120,
) -> tuple[int, int]:
    """Locate a representative test slice centered on the first strong match of ``mask``."""
    indices = np.where(mask)[0]
    if len(indices) == 0:
        return 0, min(window_hours, len(timestamps))
    center = int(indices[len(indices) // 3])
    half = window_hours // 2
    start = max(0, center - half)
    end = min(len(timestamps), start + window_hours)
    start = max(0, end - window_hours)
    return start, end


def plot_storm_and_quiet_timeseries(
    splits: SupervisedSplits,
    bilstm_pred_tecu: np.ndarray,
    unilstm_pred_tecu: np.ndarray | None,
    horizon_idx: int,
    horizon_h: int,
    output_path: str | Path,
    is_synthetic: bool = False,
) -> Path:
    """Plot observed vs predicted TEC over a disturbed storm period and a quiet period."""
    ts = pd.DatetimeIndex(splits.ts_test) + pd.Timedelta(hours=horizon_h)
    y_true = splits.target_scaler.inverse_transform(splits.y_test)[:, horizon_idx]
    bilstm_p = bilstm_pred_tecu[:, horizon_idx]
    unilstm_p = unilstm_pred_tecu[:, horizon_idx] if unilstm_pred_tecu is not None else None

    # Pick storm slice centered around deepest Dst depression.
    if np.any(splits.cond_test == "Disturbed"):
        storm_center = int(np.argmin(splits.min_dst_test))
        s0 = max(0, storm_center - 48)
        s1 = min(len(ts), s0 + 120)
        s0 = max(0, s1 - 120)
    else:
        s0, s1 = _find_contiguous_window(ts, np.ones(len(ts), dtype=bool), 120)

    q0, q1 = _find_contiguous_window(ts, splits.cond_test == "Quiet", 120)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6), dpi=160, gridspec_kw={"height_ratios": [2.2, 1.0]})
    suffix = " [SYNTHETIC]" if is_synthetic else ""

    for col_idx, (title, a, b) in enumerate(
        [("Disturbed / Storm Period", s0, s1), ("Quiet Geomagnetic Period", q0, q1)]
    ):
        ax_tec = axes[0, col_idx]
        ax_tec.plot(ts[a:b], y_true[a:b], color="#0f172a", linewidth=2.0, label="Observed TEC")
        ax_tec.plot(ts[a:b], bilstm_p[a:b], color="#1d4ed8", linewidth=1.8, linestyle="-", label="BiLSTM")
        if unilstm_p is not None:
            ax_tec.plot(
                ts[a:b], unilstm_p[a:b], color="#64748b", linewidth=1.4, linestyle="--", label="UniLSTM"
            )
        ax_tec.set_title(f"{title} (+{horizon_h}h){suffix}", fontsize=11, fontweight="bold")
        ax_tec.set_ylabel("Vertical TEC (TECU)")
        ax_tec.grid(True, linestyle=":", alpha=0.55)
        ax_tec.legend(loc="upper right", frameon=False, fontsize=8.5)

        ax_idx = axes[1, col_idx]
        ax_idx.plot(ts[a:b], splits.min_dst_test[a:b], color="#b45309", linewidth=1.5, label="Min Dst (nT)")
        ax_idx.axhline(-50, color="#b45309", linewidth=0.9, linestyle="--", alpha=0.6)
        ax_idx.set_ylabel("Dst (nT)", color="#b45309")
        ax_idx.set_xlabel("UTC Timestamp")
        ax_idx.grid(True, linestyle=":", alpha=0.45)

        ax_kp = ax_idx.twinx()
        ax_kp.bar(ts[a:b], splits.max_kp_test[a:b], width=0.035, color="#dc2626", alpha=0.28, label="Max Kp")
        ax_kp.axhline(5.0, color="#dc2626", linewidth=0.9, linestyle=":", alpha=0.6)
        ax_kp.set_ylim(0, 9.5)
        ax_kp.set_ylabel("Kp index", color="#dc2626")

    fig.autofmt_xdate()
    fig.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target)
    plt.close(fig)
    logger.info("Saved storm vs quiet time-series plot to %s.", target)
    return target


def plot_scatter_pred_vs_obs(
    splits: SupervisedSplits,
    bilstm_pred_tecu: np.ndarray,
    horizon_idx: int,
    horizon_h: int,
    output_path: str | Path,
    is_synthetic: bool = False,
) -> Path:
    """Create predicted vs observed scatter plot with 1:1 line colored by geomagnetic condition."""
    y_true = splits.target_scaler.inverse_transform(splits.y_test)[:, horizon_idx]
    y_pred = bilstm_pred_tecu[:, horizon_idx]

    fig, ax = plt.subplots(figsize=(6.8, 6.2), dpi=160)
    styles = {
        "Quiet": ("#0284c7", 0.35, "Quiet"),
        "Moderate": ("#64748b", 0.45, "Moderate"),
        "Disturbed": ("#dc2626", 0.72, "Disturbed"),
    }
    for cond, (color, alpha, label) in styles.items():
        mask = splits.cond_test == cond
        if np.any(mask):
            ax.scatter(
                y_true[mask],
                y_pred[mask],
                s=14,
                color=color,
                alpha=alpha,
                edgecolors="none",
                label=f"{label} (n={int(mask.sum())})",
            )

    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot([lo, hi], [lo, hi], color="#0f172a", linewidth=1.6, linestyle="--", label="1:1 line")

    suffix = " [SYNTHETIC]" if is_synthetic else ""
    ax.set_title(f"BiLSTM Predicted vs Observed TEC (+{horizon_h}h){suffix}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Observed Vertical TEC (TECU)")
    ax.set_ylabel("Predicted Vertical TEC (TECU)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target)
    plt.close(fig)
    logger.info("Saved scatter plot to %s.", target)
    return target

"""Alignment, cleaning, feature engineering, leak-free scaling, and sequence building."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from config import (
    FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    PreprocessingConfig,
)
from data_download import interpolate_short_gaps

logger = logging.getLogger(__name__)

ScalerType = StandardScaler | MinMaxScaler


@dataclass
class SupervisedSplits:
    """Chronological train/validation/test arrays and associated metadata."""

    X_train: np.ndarray  # (n_train, window, n_features)
    y_train: np.ndarray  # (n_train, n_horizons)
    ts_train: np.ndarray # Forecast origin UTC timestamps (datetime64[ns])
    cond_train: np.ndarray

    X_val: np.ndarray
    y_val: np.ndarray
    ts_val: np.ndarray
    cond_val: np.ndarray

    X_test: np.ndarray
    y_test: np.ndarray
    ts_test: np.ndarray
    cond_test: np.ndarray

    # Auxiliary raw TECU arrays for baselines & diagnostics on the test split.
    last_tec_test: np.ndarray      # Last observed TEC at origin t, shape (n_test,)
    clim_tec_test: np.ndarray      # 27-day same-hour causal average, shape (n_test,)
    max_kp_test: np.ndarray        # Max Kp inside [t+1, t+max_horizon]
    min_dst_test: np.ndarray       # Min Dst inside [t+1, t+max_horizon]
    dropped_rows: int
    feature_scaler: ScalerType
    target_scaler: ScalerType
    cleaned_df: pd.DataFrame


def make_scaler(scaler_type: Literal["standard", "minmax"]) -> ScalerType:
    """Instantiate an unfitted scikit-learn scaler."""
    if scaler_type == "standard":
        return StandardScaler()
    if scaler_type == "minmax":
        return MinMaxScaler(feature_range=(0.0, 1.0))
    raise ValueError(f"Unsupported scaler_type={scaler_type!r}. Choose 'standard' or 'minmax'.")


def clean_and_engineer_features(
    raw_df: pd.DataFrame,
    max_gap_hours: int = 3,
) -> tuple[pd.DataFrame, int]:
    """Reindex onto a uniform hourly UTC grid, fill gaps <= max_gap_hours, drop longer gaps.

    Adds cyclic time features: ``hour_sin``, ``hour_cos``, ``doy_sin``, ``doy_cos``.

    Args:
        raw_df: UTC-indexed DataFrame containing ``["tec", "kp", "dst", "f107"]``.
        max_gap_hours: Maximum contiguous NaN run length eligible for linear time interpolation.

    Returns:
        Tuple of ``(cleaned_engineered_df, dropped_sample_count)``.
    """
    missing_cols = [c for c in RAW_FEATURE_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Input DataFrame is missing required columns: {missing_cols}")

    df = raw_df[list(RAW_FEATURE_COLUMNS)].copy().sort_index()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    # Enforce uniform hourly UTC index before gap measurement.
    full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq="1h", tz="UTC")
    df = df.reindex(full_index)
    df.index.name = "timestamp"

    for col in RAW_FEATURE_COLUMNS:
        filled, rem = interpolate_short_gaps(df[col], max_gap_hours=max_gap_hours)
        df[col] = filled
        logger.debug("Column %s: %d NaNs remaining after <=%dh fill.", col, rem, max_gap_hours)

    before_drop = len(df)
    df = df.dropna(subset=list(RAW_FEATURE_COLUMNS)).copy()
    dropped = before_drop - len(df)
    logger.info(
        "Missing-value handling: interpolated gaps <=%dh; dropped %d rows (%d retained).",
        max_gap_hours,
        dropped,
        len(df),
    )

    # Cyclic calendar encodings prevent artificial midnight / New Year discontinuities.
    hour = df.index.hour.to_numpy(dtype=np.float64)
    doy = df.index.dayofyear.to_numpy(dtype=np.float64)
    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    return df[list(FEATURE_COLUMNS)], dropped


def label_geomagnetic_condition(
    kp_window: np.ndarray,
    dst_window: np.ndarray,
    cfg: PreprocessingConfig,
) -> str:
    """Classify a prediction window into Quiet, Disturbed, or Moderate.

    Rules (evaluated over the forecast prediction window [t+1, t+max_horizon]):
    - Quiet: ``max(Kp) < 3.0`` AND ``min(Dst) > -30.0`` nT.
    - Disturbed: ``max(Kp) >= 5.0`` OR ``min(Dst) <= -50.0`` nT.
    - Moderate: all other windows.
    """
    max_kp = float(np.max(kp_window))
    min_dst = float(np.min(dst_window))
    if max_kp >= cfg.disturbed_kp_min or min_dst <= cfg.disturbed_dst_max:
        return "Disturbed"
    if max_kp < cfg.quiet_kp_max and min_dst > cfg.quiet_dst_min:
        return "Quiet"
    return "Moderate"


def compute_causal_climatology(
    df: pd.DataFrame,
    climatology_days: int = 27,
) -> pd.Series:
    """Compute strictly causal 27-day same-hour rolling average TEC (TECU).

    For each timestamp ``tau``, computes the mean of TEC at the same UTC hour
    over the preceding ``climatology_days`` days (strictly excluding ``tau`` itself).
    """
    tec = df[TARGET_COLUMN]
    clim = tec.groupby(df.index.hour).transform(
        lambda s: s.shift(1).rolling(window=climatology_days, min_periods=1).mean()
    )
    return clim.fillna(tec)


def fit_scalers_train_only(
    train_df: pd.DataFrame,
    scaler_type: Literal["standard", "minmax"] = "standard",
) -> tuple[ScalerType, ScalerType]:
    """Fit feature and target scalers exclusively on training split data."""
    feature_scaler = make_scaler(scaler_type)
    target_scaler = make_scaler(scaler_type)
    feature_scaler.fit(train_df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64))
    target_scaler.fit(train_df[[TARGET_COLUMN]].to_numpy(dtype=np.float64))
    return feature_scaler, target_scaler


def save_scalers(
    feature_scaler: ScalerType,
    target_scaler: ScalerType,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Persist fitted scalers to disk with joblib."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    feat_path = out / "feature_scaler.joblib"
    tgt_path = out / "target_scaler.joblib"
    joblib.dump(feature_scaler, feat_path)
    joblib.dump(target_scaler, tgt_path)
    logger.info("Saved scalers to %s and %s.", feat_path, tgt_path)
    return feat_path, tgt_path


def load_scalers(output_dir: str | Path) -> tuple[ScalerType, ScalerType]:
    """Load persisted feature and target scalers from disk."""
    out = Path(output_dir)
    feat_path = out / "feature_scaler.joblib"
    tgt_path = out / "target_scaler.joblib"
    if not feat_path.exists() or not tgt_path.exists():
        raise FileNotFoundError(
            f"Scaler artifacts missing in {out}. Expected {feat_path.name} and {tgt_path.name}."
        )
    return joblib.load(feat_path), joblib.load(tgt_path)


def build_sequences(
    scaled_features: np.ndarray,
    scaled_target: np.ndarray,
    raw_kp: np.ndarray,
    raw_dst: np.ndarray,
    raw_tec: np.ndarray,
    clim_tec: np.ndarray,
    timestamps: pd.DatetimeIndex,
    cfg: PreprocessingConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct contiguous supervised sliding windows without bridging dropped gaps.

    For each valid forecast origin index ``t``:
    - Input ``X`` covers ``[t - window + 1, ..., t]`` (length ``window``).
    - Target ``y`` contains scaled TEC at ``[t + h for h in cfg.horizons]``.
    - Condition label inspects raw ``Kp`` and ``Dst`` across ``[t + 1, ..., t + max_h]``.
    - Climatology array stores the strictly causal 27-day same-target-hour TEC at ``t + h``.
    """
    window = cfg.window_size
    horizons = cfg.horizons
    max_h = max(horizons)
    n = len(scaled_features)
    expected_span_ns = np.int64((window - 1 + max_h) * 3600) * np.int64(1_000_000_000)

    ts_ns = timestamps.asi8  # int64 nanoseconds since epoch

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    origin_ts: list[np.int64] = []
    cond_list: list[str] = []
    last_tec_list: list[float] = []
    clim_tec_list: list[np.ndarray] = []
    max_kp_list: list[float] = []
    min_dst_list: list[float] = []

    for origin in range(window - 1, n - max_h):
        start_idx = origin - window + 1
        end_idx = origin + max_h

        # Skip sequences that span a dropped >3h gap.
        if (ts_ns[end_idx] - ts_ns[start_idx]) != expected_span_ns:
            continue

        x_win = scaled_features[start_idx : origin + 1]
        y_vec = scaled_target[[origin + h for h in horizons]]
        clim_vec = clim_tec[[origin + h for h in horizons]]
        kp_win = raw_kp[origin + 1 : end_idx + 1]
        dst_win = raw_dst[origin + 1 : end_idx + 1]

        X_list.append(x_win)
        y_list.append(y_vec)
        origin_ts.append(ts_ns[origin])
        cond_list.append(label_geomagnetic_condition(kp_win, dst_win, cfg))
        last_tec_list.append(float(raw_tec[origin]))
        clim_tec_list.append(clim_vec)
        max_kp_list.append(float(np.max(kp_win)))
        min_dst_list.append(float(np.min(dst_win)))

    if not X_list:
        raise ValueError(
            "Zero contiguous supervised sequences could be constructed. "
            "Check data length, window_size, horizons, and missing-data gaps."
        )

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32)
    ts_arr = pd.to_datetime(np.asarray(origin_ts), utc=True).to_numpy()
    cond_arr = np.asarray(cond_list, dtype=object)
    last_tec = np.asarray(last_tec_list, dtype=np.float64)
    clim_arr = np.asarray(clim_tec_list, dtype=np.float64)
    max_kp = np.asarray(max_kp_list, dtype=np.float64)
    min_dst = np.asarray(min_dst_list, dtype=np.float64)

    return X, y, ts_arr, cond_arr, last_tec, clim_arr, max_kp, min_dst


def prepare_supervised_splits(
    raw_df: pd.DataFrame,
    cfg: PreprocessingConfig,
    max_gap_hours: int = 3,
) -> SupervisedSplits:
    """End-to-end preprocessing returning leak-free chronological train/val/test splits.

    Scalers are fitted strictly on rows falling within the chronological training
    slice (first ``train_ratio`` fraction of cleaned timestamps) before transforming
    validation and test rows.
    """
    cleaned, dropped = clean_and_engineer_features(raw_df, max_gap_hours=max_gap_hours)
    clim_series = compute_causal_climatology(cleaned, climatology_days=cfg.climatology_days)

    n_rows = len(cleaned)
    train_end_row = int(n_rows * cfg.train_ratio)
    val_end_row = int(n_rows * (cfg.train_ratio + cfg.val_ratio))

    train_cut_ts = cleaned.index[train_end_row - 1]
    val_cut_ts = cleaned.index[val_end_row - 1]

    # Fit scalers ONLY on training slice (strictly no data leakage).
    train_slice = cleaned.iloc[:train_end_row]
    feature_scaler, target_scaler = fit_scalers_train_only(train_slice, cfg.scaler_type)

    scaled_features = feature_scaler.transform(
        cleaned[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    )
    scaled_target = target_scaler.transform(
        cleaned[[TARGET_COLUMN]].to_numpy(dtype=np.float64)
    ).ravel()

    raw_kp = cleaned["kp"].to_numpy(dtype=np.float64)
    raw_dst = cleaned["dst"].to_numpy(dtype=np.float64)
    raw_tec = cleaned[TARGET_COLUMN].to_numpy(dtype=np.float64)
    clim_vals = clim_series.to_numpy(dtype=np.float64)

    X, y, ts_arr, cond_arr, last_tec, clim_arr, max_kp, min_dst = build_sequences(
        scaled_features=scaled_features,
        scaled_target=scaled_target,
        raw_kp=raw_kp,
        raw_dst=raw_dst,
        raw_tec=raw_tec,
        clim_tec=clim_vals,
        timestamps=cleaned.index,
        cfg=cfg,
    )

    # Split sequences chronologically by their forecast origin timestamp.
    ts_index = pd.DatetimeIndex(ts_arr)
    max_h_delta = pd.Timedelta(hours=max(cfg.horizons))
    train_mask = (ts_index + max_h_delta) <= train_cut_ts
    val_mask = (ts_index > train_cut_ts) & ((ts_index + max_h_delta) <= val_cut_ts)
    test_mask = ts_index > val_cut_ts

    # Verify strict temporal integrity and zero NaNs/Infs before training.
    assert np.isfinite(X).all(), "Feature tensor X contains NaN or Inf values."
    assert np.isfinite(y).all(), "Target tensor y contains NaN or Inf values."
    assert X.shape[1] == cfg.window_size, f"Expected window {cfg.window_size}, got {X.shape[1]}."
    assert X.shape[2] == len(FEATURE_COLUMNS), (
        f"Expected {len(FEATURE_COLUMNS)} features, got {X.shape[2]}."
    )
    assert y.shape[1] == len(cfg.horizons), (
        f"Expected {len(cfg.horizons)} horizons, got {y.shape[1]}."
    )
    assert train_mask.any() and val_mask.any() and test_mask.any(), (
        "One or more chronological splits are empty. Provide a longer dataset."
    )

    logger.info(
        "Chronological splits (window=%d, horizons=%s): train=%d, val=%d, test=%d.",
        cfg.window_size,
        cfg.horizons,
        int(train_mask.sum()),
        int(val_mask.sum()),
        int(test_mask.sum()),
    )

    return SupervisedSplits(
        X_train=X[train_mask],
        y_train=y[train_mask],
        ts_train=ts_arr[train_mask],
        cond_train=cond_arr[train_mask],
        X_val=X[val_mask],
        y_val=y[val_mask],
        ts_val=ts_arr[val_mask],
        cond_val=cond_arr[val_mask],
        X_test=X[test_mask],
        y_test=y[test_mask],
        ts_test=ts_arr[test_mask],
        cond_test=cond_arr[test_mask],
        last_tec_test=last_tec[test_mask],
        clim_tec_test=clim_arr[test_mask],
        max_kp_test=max_kp[test_mask],
        min_dst_test=min_dst[test_mask],
        dropped_rows=dropped,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        cleaned_df=cleaned,
    )

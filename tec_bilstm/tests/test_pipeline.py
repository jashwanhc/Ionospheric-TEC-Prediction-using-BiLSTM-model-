"""Unit tests for IONEX parser, leak-free scaling, sequence builder, and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import FEATURE_COLUMNS, PreprocessingConfig
from data_download import (
    bilinear_interpolate_tec,
    interpolate_short_gaps,
    parse_ionex_text,
)
from evaluate import compute_metrics
from preprocessing import (
    build_sequences,
    compute_causal_climatology,
    fit_scalers_train_only,
    label_geomagnetic_condition,
    prepare_supervised_splits,
)

SAMPLE_IONEX = """\
     1.0            IONOSPHERE MAPS     GPS                 IONEX VERSION / TYPE
    -1                                                      EXPONENT
                                                            END OF HEADER
     1                                                      START OF TEC MAP
  2024   5  10   0   0   0                                  EPOCH OF CURRENT MAP
    30.0  75.0  80.0   5.0 450.0                            LAT/LON1/LON2/DLON/H
  400  500
    25.0  75.0  80.0   5.0 450.0                            LAT/LON1/LON2/DLON/H
  200  300
     1                                                      END OF TEC MAP
     2                                                      START OF TEC MAP
  2024   5  10   2   0   0                                  EPOCH OF CURRENT MAP
    30.0  75.0  80.0   5.0 450.0                            LAT/LON1/LON2/DLON/H
  420 9999
    25.0  75.0  80.0   5.0 450.0                            LAT/LON1/LON2/DLON/H
  220  320
     2                                                      END OF TEC MAP
"""


def test_parse_ionex_and_bilinear_interpolation() -> None:
    """Verify IONEX scaling (10^-1), fill-value masking, and exact bilinear interpolation."""
    maps = parse_ionex_text(SAMPLE_IONEX)
    assert len(maps) == 2
    first = maps[0]

    # Grid corners: lat 25: [20, 30] TECU; lat 30: [40, 50] TECU at lon [75, 80].
    midpoint = bilinear_interpolate_tec(first, latitude=27.5, longitude=77.5)
    assert midpoint == pytest.approx(35.0, abs=1e-6)

    # Check exact corner match at (30.0N, 80.0E) -> 50.0 TECU.
    assert bilinear_interpolate_tec(first, 30.0, 80.0) == pytest.approx(50.0, abs=1e-6)

    # Second map has fill value 9999 at (30.0N, 80.0E) -> must return NaN.
    second = maps[1]
    assert np.isnan(bilinear_interpolate_tec(second, 27.5, 77.5))


def test_interpolate_short_gaps_only() -> None:
    """Gaps <= 3 h must be filled; contiguous gaps > 3 h must remain NaN."""
    idx = pd.date_range("2024-01-01", periods=20, freq="1h", tz="UTC")
    vals = np.arange(20, dtype=float)
    s = pd.Series(vals, index=idx)
    # Short gap of 2 h (indices 3, 4)
    s.iloc[3:5] = np.nan
    # Long gap of 5 h (indices 10..14)
    s.iloc[10:15] = np.nan

    filled, remaining = interpolate_short_gaps(s, max_gap_hours=3)
    assert filled.iloc[3] == pytest.approx(3.0)
    assert filled.iloc[4] == pytest.approx(4.0)
    assert remaining == 5
    assert filled.iloc[10:15].isna().all()


def test_scaler_no_data_leakage() -> None:
    """Changing validation/test extreme values must NOT alter training scaler parameters."""
    idx = pd.date_range("2023-01-01", periods=240, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    df_base = pd.DataFrame(
        {
            "tec": 20.0 + rng.normal(0.0, 2.0, size=240),
            "kp": rng.uniform(0.0, 4.0, size=240),
            "dst": rng.uniform(-30.0, 5.0, size=240),
            "f107": rng.uniform(100.0, 140.0, size=240),
        },
        index=idx,
    )
    df_mutated = df_base.copy()
    # Inject massive outlier ONLY in the final (test) portion.
    df_mutated.iloc[200:, 0] = 5000.0

    cfg = PreprocessingConfig(window_size=12, horizons=[1, 3, 6], scaler_type="standard")
    splits_a = prepare_supervised_splits(df_base, cfg)
    splits_b = prepare_supervised_splits(df_mutated, cfg)

    np.testing.assert_allclose(
        splits_a.feature_scaler.mean_,
        splits_b.feature_scaler.mean_,
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        splits_a.feature_scaler.scale_,
        splits_b.feature_scaler.scale_,
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        splits_a.target_scaler.mean_,
        splits_b.target_scaler.mean_,
        rtol=0.0,
        atol=1e-12,
    )

    # Also verify fit_scalers_train_only matches directly.
    feat_scaler, _ = fit_scalers_train_only(splits_a.cleaned_df.iloc[:168], "standard")
    np.testing.assert_allclose(feat_scaler.mean_, splits_a.feature_scaler.mean_, atol=1e-12)


def test_sequence_builder_and_gap_skipping() -> None:
    """Sequences must respect shapes, target alignment, and skip dropped >3h gaps."""
    idx_left = pd.date_range("2024-01-01 00:00", periods=40, freq="1h", tz="UTC")
    # Jump 6 hours forward to simulate a dropped >3h gap.
    idx_right = pd.date_range("2024-01-02 22:00", periods=40, freq="1h", tz="UTC")
    idx = idx_left.append(idx_right)

    n = len(idx)
    n_feat = len(FEATURE_COLUMNS)
    features = np.tile(np.arange(n, dtype=np.float64)[:, None], (1, n_feat))
    target = np.arange(n, dtype=np.float64)
    kp = np.full(n, 1.5)
    dst = np.full(n, -10.0)
    clim = target.copy()

    cfg = PreprocessingConfig(window_size=24, horizons=[1, 3, 6])
    X, y, ts_arr, cond, _, _, _, _ = build_sequences(
        scaled_features=features,
        scaled_target=target,
        raw_kp=kp,
        raw_dst=dst,
        raw_tec=target,
        clim_tec=clim,
        timestamps=idx,
        cfg=cfg,
    )

    # Each 40-hour contiguous block yields 40 - 24 - 6 + 1 = 11 valid sequences.
    assert X.shape == (22, 24, n_feat)
    assert y.shape == (22, 3)
    assert len(ts_arr) == 22
    assert np.all(cond == "Quiet")

    # Verify exact horizon targets for sequence 0 (origin index 23 -> targets 24, 26, 29).
    np.testing.assert_allclose(y[0], [24.0, 26.0, 29.0])


def test_condition_labeling_rules() -> None:
    """Confirm Quiet, Moderate, and Disturbed boundary logic."""
    cfg = PreprocessingConfig()
    assert label_geomagnetic_condition(np.array([2.0, 2.7]), np.array([-10.0, -25.0]), cfg) == "Quiet"
    assert label_geomagnetic_condition(np.array([3.0, 2.0]), np.array([-15.0, -10.0]), cfg) == "Moderate"
    assert label_geomagnetic_condition(np.array([1.5, 2.0]), np.array([-30.0, -40.0]), cfg) == "Moderate"
    assert label_geomagnetic_condition(np.array([5.0, 2.0]), np.array([-10.0, -10.0]), cfg) == "Disturbed"
    assert label_geomagnetic_condition(np.array([2.0, 2.0]), np.array([-50.0, -20.0]), cfg) == "Disturbed"


def test_compute_metrics_and_mape_threshold() -> None:
    """Verify RMSE, MAE, Pearson r, and near-zero exclusion in MAPE."""
    y_true = np.array([0.2, 10.0, 20.0, 40.0])
    y_pred = np.array([0.5, 11.0, 18.0, 44.0])
    m = compute_metrics(y_true, y_pred, min_tec_for_mape=1.0)

    # First element (0.2 < 1.0) excluded from MAPE denominator.
    expected_mape = np.mean([1.0 / 10.0, 2.0 / 20.0, 4.0 / 40.0]) * 100.0
    assert m["n"] == 4
    assert m["n_mape"] == 3
    assert m["mape"] == pytest.approx(expected_mape, abs=1e-6)
    assert m["mae"] == pytest.approx(np.mean([0.3, 1.0, 2.0, 4.0]), abs=1e-6)
    assert m["rmse"] == pytest.approx(np.sqrt(np.mean([0.09, 1.0, 4.0, 16.0])), abs=1e-6)
    assert m["pearson_r"] > 0.99


def test_causal_climatology_no_future_leak() -> None:
    """Causal 27-day same-hour average must not depend on future TEC values."""
    idx = pd.date_range("2024-01-01", periods=24 * 10, freq="1h", tz="UTC")
    df_a = pd.DataFrame({"tec": np.full(len(idx), 25.0)}, index=idx)
    df_b = df_a.copy()
    df_b.iloc[24 * 5 :] = 999.0  # Alter future days 5..9

    clim_a = compute_causal_climatology(df_a, climatology_days=27)
    clim_b = compute_causal_climatology(df_b, climatology_days=27)

    # Values on days 0..4 must remain identical.
    np.testing.assert_allclose(clim_a.iloc[: 24 * 5], clim_b.iloc[: 24 * 5], atol=1e-12)

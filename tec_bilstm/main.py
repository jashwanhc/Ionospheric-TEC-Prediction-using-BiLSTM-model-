"""End-to-end training, baseline comparison, and evaluation pipeline for TEC BiLSTM forecasting."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from config import DataConfig, ModelConfig, PipelineConfig, PreprocessingConfig, SiteConfig
from data_download import load_or_generate_dataset
from evaluate import (
    evaluate_all_models,
    metrics_to_markdown,
    plot_loss_curves,
    plot_scatter_pred_vs_obs,
    plot_storm_and_quiet_timeseries,
    save_metrics_reports,
)
from preprocessing import prepare_supervised_splits, save_scalers
from train import predict_batches, train_model

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the TEC BiLSTM pipeline."""
    parser = argparse.ArgumentParser(
        description="Ionospheric TEC prediction with PyTorch BiLSTM under quiet & disturbed conditions."
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force SYNTHETIC dataset generation (skips CDDIS/IGN IONEX and OMNI2 downloads).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        nargs="+",
        default=[1, 3, 6],
        help="One or more forecast horizons in hours ahead (default: 1 3 6).",
    )
    parser.add_argument(
        "--site-lat",
        type=float,
        default=28.6,
        help="Site geographic latitude in degrees north (default: 28.6).",
    )
    parser.add_argument(
        "--site-lon",
        type=float,
        default=77.2,
        help="Site geographic longitude in degrees east (default: 77.2).",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2018,
        help="Start year for training/evaluation dataset (default: 2018).",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=2024,
        help="End year for training/evaluation dataset (default: 2024).",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=24,
        help="Input lookback window length in hours (default: 24).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Maximum training epochs (default: 100).",
    )
    parser.add_argument(
        "--scaler",
        type=str,
        choices=["standard", "minmax"],
        default="standard",
        help="Feature/target scaler type fitted strictly on training split (default: standard).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory for checkpoints, scalers, metrics, and plots (default: outputs).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory for cached IONEX and OMNI2 downloads (default: data).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def configure_logging() -> None:
    """Configure structured timestamped logging without bare print statements."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def run_pipeline(args: argparse.Namespace) -> None:
    """Execute data loading, preprocessing, training, evaluation, and artifact export."""
    cfg = PipelineConfig(
        site=SiteConfig(latitude=args.site_lat, longitude=args.site_lon),
        data=DataConfig(
            start_year=args.start_year,
            end_year=args.end_year,
            data_dir=args.data_dir,
            ionex_cache_dir=str(Path(args.data_dir) / "ionex"),
            omni_cache_dir=str(Path(args.data_dir) / "omni"),
            use_synthetic=args.synthetic,
        ),
        preprocessing=PreprocessingConfig(
            window_size=args.window_size,
            horizons=args.horizon,
            scaler_type=args.scaler,
        ),
        model=ModelConfig(max_epochs=args.epochs),
        output_dir=args.output_dir,
        seed=args.seed,
    )
    cfg.ensure_dirs()

    logger.info(
        "Starting TEC BiLSTM pipeline | framework=%s | site=(%.2fN, %.2fE) | horizons=%s",
        cfg.model.framework,
        cfg.site.latitude,
        cfg.site.longitude,
        cfg.preprocessing.horizons,
    )

    # 1. Load real IONEX + OMNI2 series or fall back to SYNTHETIC generator.
    raw_df, is_synthetic = load_or_generate_dataset(cfg.data, cfg.site, seed=cfg.seed)
    cfg.data.is_synthetic = is_synthetic
    data_tag = "SYNTHETIC" if is_synthetic else "REAL IONEX/OMNI2"
    logger.info("Dataset loaded [%s]: %d hourly rows.", data_tag, len(raw_df))

    # 2. Clean, engineer cyclic features, scale (train-only), and build chronological splits.
    splits = prepare_supervised_splits(
        raw_df=raw_df,
        cfg=cfg.preprocessing,
        max_gap_hours=cfg.data.max_gap_hours,
    )
    save_scalers(splits.feature_scaler, splits.target_scaler, cfg.output_dir)
    cfg_path = cfg.save(Path(cfg.output_dir) / "config.json")
    logger.info("Saved pipeline configuration to %s.", cfg_path)

    # 3. Train BiLSTM and identical-hyperparameter Unidirectional LSTM baseline.
    bilstm_res = train_model(
        model_type="bilstm",
        X_train=splits.X_train,
        y_train=splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        cfg=cfg.model,
        output_dir=cfg.output_dir,
        seed=cfg.seed,
    )
    unilstm_res = train_model(
        model_type="lstm",
        X_train=splits.X_train,
        y_train=splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        cfg=cfg.model,
        output_dir=cfg.output_dir,
        seed=cfg.seed,
    )

    # 4. Run test-set inference and inverse-scale predictions to TECU.
    bilstm_pred_tecu = splits.target_scaler.inverse_transform(
        predict_batches(bilstm_res.model, splits.X_test)
    )
    unilstm_pred_tecu = splits.target_scaler.inverse_transform(
        predict_batches(unilstm_res.model, splits.X_test)
    )

    # 5. Evaluate all models across horizons and Quiet / Moderate / Disturbed subsets.
    metrics_df = evaluate_all_models(
        splits=splits,
        model_predictions_tecu={
            "BiLSTM": bilstm_pred_tecu,
            "UniLSTM": unilstm_pred_tecu,
        },
        cfg=cfg,
        is_synthetic=is_synthetic,
    )
    save_metrics_reports(
        metrics_df=metrics_df,
        output_dir=cfg.output_dir,
        min_tec_for_mape=cfg.preprocessing.min_tec_for_mape,
        is_synthetic=is_synthetic,
    )
    logger.info(
        "\n%s",
        metrics_to_markdown(metrics_df, cfg.preprocessing.min_tec_for_mape, is_synthetic),
    )

    # 6. Generate publication-ready evaluation plots (using the first requested horizon).
    out_dir = Path(cfg.output_dir)
    plot_loss_curves([bilstm_res, unilstm_res], out_dir / "loss_curves.png", is_synthetic)
    plot_storm_and_quiet_timeseries(
        splits=splits,
        bilstm_pred_tecu=bilstm_pred_tecu,
        unilstm_pred_tecu=unilstm_pred_tecu,
        horizon_idx=0,
        horizon_h=cfg.preprocessing.horizons[0],
        output_path=out_dir / "timeseries_storm_vs_quiet.png",
        is_synthetic=is_synthetic,
    )
    plot_scatter_pred_vs_obs(
        splits=splits,
        bilstm_pred_tecu=bilstm_pred_tecu,
        horizon_idx=0,
        horizon_h=cfg.preprocessing.horizons[0],
        output_path=out_dir / "scatter_pred_vs_obs.png",
        is_synthetic=is_synthetic,
    )

    logger.info("Pipeline completed cleanly [%s]. Artifacts saved in %s.", data_tag, out_dir)


if __name__ == "__main__":
    configure_logging()
    run_pipeline(parse_args())

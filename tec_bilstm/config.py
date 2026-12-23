"""Configuration dataclasses and defaults for the Ionospheric TEC BiLSTM pipeline.

All hyperparameters, site coordinates, data sources, preprocessing rules,
geomagnetic condition thresholds, and artifact paths are centralized here.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

FEATURE_COLUMNS: tuple[str, ...] = (
    "tec",
    "kp",
    "dst",
    "f107",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
)

RAW_FEATURE_COLUMNS: tuple[str, ...] = ("tec", "kp", "dst", "f107")
TARGET_COLUMN: str = "tec"


@dataclass
class SiteConfig:
    """Geographic coordinates of the GNSS evaluation site."""

    latitude: float = 28.6
    longitude: float = 77.2
    name: str = "New Delhi (default)"

    def __post_init__(self) -> None:
        if not -87.5 <= self.latitude <= 87.5:
            raise ValueError(
                f"Latitude {self.latitude} is outside standard IONEX coverage [-87.5, 87.5]."
            )
        if not -180.0 <= self.longitude <= 180.0:
            raise ValueError(
                f"Longitude {self.longitude} must be in [-180.0, 180.0]."
            )


@dataclass
class DataConfig:
    """Date range, caching paths, and external data source settings."""

    # 2018-2024 spans solar minimum through Solar Cycle 25 peak:
    # 70% train ≈ 4.9 years, 15% val ≈ 1.05 years, 15% test ≈ 1.05 years.
    start_year: int = 2018
    end_year: int = 2024
    data_dir: str = "data"
    ionex_cache_dir: str = "data/ionex"
    omni_cache_dir: str = "data/omni"
    max_gap_hours: int = 3
    use_synthetic: bool = False
    is_synthetic: bool = False

    # Public archive URL templates (CDDIS requires Earthdata ~/.netrc credentials).
    cddis_ionex_template: str = (
        "https://cddis.nasa.gov/archive/gnss/products/ionex/"
        "{year}/{doy:03d}/igsg{doy:03d}0.{yy:02d}i.Z"
    )
    igs_ign_ionex_template: str = (
        "https://igs.ign.fr/pub/igs/products/ionosphere/"
        "{year}/{doy:03d}/igsg{doy:03d}0.{yy:02d}i.Z"
    )
    omni2_yearly_template: str = (
        "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"
    )
    gfz_kp_url: str = (
        "https://kp.gfz-potsdam.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
    )
    request_timeout_s: int = 30


@dataclass
class PreprocessingConfig:
    """Sequence windowing, splitting, scaling, and condition thresholds."""

    window_size: int = 24
    horizons: list[int] = field(default_factory=lambda: [1, 3, 6])
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    scaler_type: Literal["standard", "minmax"] = "standard"

    # Geomagnetic condition thresholds evaluated over the prediction window [t+1, t+max_horizon].
    quiet_kp_max: float = 3.0        # Quiet requires Kp < 3.0
    quiet_dst_min: float = -30.0     # Quiet requires Dst > -30 nT
    disturbed_kp_min: float = 5.0    # Disturbed if Kp >= 5.0
    disturbed_dst_max: float = -50.0 # Disturbed if Dst <= -50 nT

    # Evaluation threshold for MAPE (%) to avoid division-by-zero blowup near nighttime lows.
    min_tec_for_mape: float = 1.0

    # Climatology baseline window (solar rotation period in days).
    climatology_days: int = 27

    def __post_init__(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.4f}."
            )
        if not self.horizons or any(h < 1 for h in self.horizons):
            raise ValueError(f"Horizons must be positive integers, got {self.horizons}.")
        self.horizons = sorted(set(int(h) for h in self.horizons))


@dataclass
class ModelConfig:
    """Neural network architecture hyperparameters (PyTorch)."""

    framework: str = "pytorch"
    lstm1_units: int = 64
    lstm2_units: int = 32
    dropout: float = 0.2
    dense_units: int = 32
    learning_rate: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 100
    early_stopping_patience: int = 10
    lr_scheduler_patience: int = 5
    lr_scheduler_factor: float = 0.5
    min_lr: float = 1e-6
    grad_clip_norm: float = 1.0


@dataclass
class PipelineConfig:
    """Top-level configuration aggregating all pipeline stages."""

    site: SiteConfig = field(default_factory=SiteConfig)
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    output_dir: str = "outputs"
    seed: int = 42
    feature_columns: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    target_column: str = TARGET_COLUMN

    def ensure_dirs(self) -> None:
        """Create required data and output directories if absent."""
        Path(self.data.data_dir).mkdir(parents=True, exist_ok=True)
        Path(self.data.ionex_cache_dir).mkdir(parents=True, exist_ok=True)
        Path(self.data.omni_cache_dir).mkdir(parents=True, exist_ok=True)
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        """Convert configuration to a JSON-serializable dictionary."""
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        """Persist configuration as formatted JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> PipelineConfig:
        """Reconstruct a PipelineConfig from a JSON file."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Configuration file not found: {source}")
        raw = json.loads(source.read_text(encoding="utf-8"))
        return cls(
            site=SiteConfig(**raw["site"]),
            data=DataConfig(**raw["data"]),
            preprocessing=PreprocessingConfig(**raw["preprocessing"]),
            model=ModelConfig(**raw["model"]),
            output_dir=raw.get("output_dir", "outputs"),
            seed=raw.get("seed", 42),
            feature_columns=raw.get("feature_columns", list(FEATURE_COLUMNS)),
            target_column=raw.get("target_column", TARGET_COLUMN),
        )

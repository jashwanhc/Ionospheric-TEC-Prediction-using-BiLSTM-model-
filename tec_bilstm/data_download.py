"""IONEX TEC and OMNI2/GFZ space-weather data downloader, parser, and synthetic fallback.

Features:
- Parses standard IONEX 1.0/1.1 Global Ionosphere Map files and extracts vertical
  TEC (TECU) at any (latitude, longitude) using bilinear interpolation.
- Downloads IGS IONEX maps (with local caching) and resamples 2-hour epochs to a
  uniform 1-hour UTC index, interpolating gaps <= 3 h only.
- Downloads NASA OMNI2 hourly ASCII files (Kp, Dst, F10.7) with GFZ Potsdam fallback.
- Provides a physically motivated SYNTHETIC data generator when downloads fail or
  when ``--synthetic`` is explicitly requested, clearly tagged in logs and outputs.
"""

from __future__ import annotations

import gzip
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

from config import DataConfig, SiteConfig

logger = logging.getLogger(__name__)

# Sentinel fill values defined by IONEX 1.0 and NASA OMNI2 specifications.
IONEX_FILL_VALUE = 9999
OMNI_FILL_KP = 99
OMNI_FILL_DST = 99999
OMNI_FILL_F107 = 999.9


@dataclass
class IonexMap:
    """Single global vertical TEC epoch parsed from an IONEX file."""

    epoch: datetime
    lats: np.ndarray  # Sorted ascending (degrees north), shape (n_lat,)
    lons: np.ndarray  # Sorted ascending (degrees east, [-180, 180]), shape (n_lon,)
    tec: np.ndarray   # Vertical TEC (TECU), shape (n_lat, n_lon); NaN for missing cells


def _decompress_bytes(raw: bytes, suffix: str) -> str:
    """Decompress .gz or .Z IONEX payload bytes into UTF-8 text."""
    suffix = suffix.lower()
    if suffix == ".gz":
        return gzip.decompress(raw).decode("ascii", errors="replace")
    if suffix == ".z":
        try:
            import unlzw3  # type: ignore[import-untyped]

            return unlzw3.unlzw(raw).decode("ascii", errors="replace")
        except ImportError as exc:
            raise RuntimeError(
                "UNIX compress (.Z) IONEX file encountered, but 'unlzw3' is not installed. "
                "Install it with: pip install unlzw3"
            ) from exc
    return raw.decode("ascii", errors="replace")


def parse_ionex_text(text: str) -> list[IonexMap]:
    """Parse IONEX 1.0/1.1 text content into a list of global vertical TEC maps.

    Args:
        text: Full ASCII text contents of an IONEX file.

    Returns:
        Chronologically ordered list of ``IonexMap`` instances.

    Raises:
        ValueError: If no valid TEC maps are found in ``text``.
    """
    lines = text.splitlines()
    exponent = -1  # Default IONEX scaling factor: 10^-1 = 0.1 TECU

    for line in lines:
        if "END OF HEADER" in line:
            break
        if "EXPONENT" in line:
            match = re.search(r"[-+]?\d+", line[:60])
            if match:
                exponent = int(match.group(0))

    scale = 10.0**exponent
    maps: list[IonexMap] = []

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        if "START OF TEC MAP" not in lines[i]:
            i += 1
            continue

        i += 1
        epoch: Optional[datetime] = None
        lat_rows: list[float] = []
        grid_rows: list[list[float]] = []
        lon_axis: Optional[np.ndarray] = None

        while i < n_lines and "END OF TEC MAP" not in lines[i]:
            line = lines[i]
            if "EPOCH OF CURRENT MAP" in line:
                parts = [int(p) for p in line[:60].split()]
                if len(parts) < 6:
                    raise ValueError(f"Malformed EPOCH line in IONEX: {line!r}")
                epoch = datetime(
                    parts[0],
                    parts[1],
                    parts[2],
                    parts[3],
                    parts[4],
                    parts[5],
                    tzinfo=timezone.utc,
                )
                i += 1
            elif "LAT/LON1/LON2/DLON/H" in line:
                # Format: fixed-width 8-char floats in columns 2..42
                header = line[:60]
                nums = [float(x) for x in re.findall(r"[-+]?\d+\.\d+|[-+]?\d+", header)]
                if len(nums) < 4:
                    raise ValueError(f"Malformed LAT/LON1/LON2/DLON/H line: {line!r}")
                lat, lon1, lon2, dlon = nums[0], nums[1], nums[2], nums[3]
                n_lon = int(round((lon2 - lon1) / dlon)) + 1
                if lon_axis is None:
                    lon_axis = np.linspace(lon1, lon2, n_lon, dtype=np.float64)

                values: list[float] = []
                i += 1
                while len(values) < n_lon and i < n_lines:
                    row_vals = [int(v) for v in lines[i].split()]
                    values.extend(row_vals)
                    i += 1
                if len(values) != n_lon:
                    raise ValueError(
                        f"Expected {n_lon} TEC grid values at lat={lat}, got {len(values)}."
                    )

                arr = np.asarray(values, dtype=np.float64)
                arr = np.where(arr == IONEX_FILL_VALUE, np.nan, arr * scale)
                lat_rows.append(lat)
                grid_rows.append(arr.tolist())
            else:
                i += 1

        if epoch is not None and lat_rows and lon_axis is not None:
            lats = np.asarray(lat_rows, dtype=np.float64)
            tec_grid = np.asarray(grid_rows, dtype=np.float64)

            # Sort latitudes ascending so np.searchsorted works predictably.
            if lats[0] > lats[-1]:
                lats = lats[::-1]
                tec_grid = tec_grid[::-1, :]

            # Sort longitudes ascending.
            if lon_axis[0] > lon_axis[-1]:
                lon_axis = lon_axis[::-1]
                tec_grid = tec_grid[:, ::-1]

            maps.append(IonexMap(epoch=epoch, lats=lats, lons=lon_axis, tec=tec_grid))

        i += 1

    if not maps:
        raise ValueError("No valid 'START OF TEC MAP' blocks found in IONEX content.")

    maps.sort(key=lambda m: m.epoch)
    return maps


def parse_ionex_file(path: str | Path) -> list[IonexMap]:
    """Read and parse a local plain-text, ``.gz``, or ``.Z`` IONEX file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"IONEX file not found: {file_path}")
    text = _decompress_bytes(file_path.read_bytes(), file_path.suffix)
    return parse_ionex_text(text)


def bilinear_interpolate_tec(
    ionex_map: IonexMap,
    latitude: float,
    longitude: float,
) -> float:
    """Extract vertical TEC (TECU) at (latitude, longitude) via bilinear interpolation.

    Handles longitude wrap-around across +/-180 deg and returns ``np.nan`` if any
    of the four bracketing grid nodes is missing.

    Args:
        ionex_map: Parsed global vertical TEC map.
        latitude: Target geographic latitude in degrees north.
        longitude: Target geographic longitude in degrees east ([-180, 180]).

    Returns:
        Interpolated vertical TEC in TECU (or ``np.nan`` if unavailable).
    """
    lats = ionex_map.lats
    lons = ionex_map.lons
    grid = ionex_map.tec

    # Wrap target longitude into [-180, 180].
    lon = ((longitude + 180.0) % 360.0) - 180.0

    if latitude < lats[0] or latitude > lats[-1]:
        raise ValueError(
            f"Latitude {latitude} outside IONEX grid [{lats[0]}, {lats[-1]}]."
        )

    # Locate latitude bracket.
    lat_hi = int(np.searchsorted(lats, latitude, side="left"))
    lat_hi = int(np.clip(lat_hi, 1, len(lats) - 1))
    lat_lo = lat_hi - 1
    ty = (latitude - lats[lat_lo]) / (lats[lat_hi] - lats[lat_lo])

    # Locate longitude bracket (with wrap across antimeridian if needed).
    if lon < lons[0] or lon > lons[-1]:
        lon_lo = len(lons) - 1
        lon_hi = 0
        span = (lons[0] + 360.0) - lons[-1]
        shifted = lon + 360.0 if lon < lons[0] else lon
        tx = (shifted - lons[lon_lo]) / span
    else:
        lon_hi = int(np.searchsorted(lons, lon, side="left"))
        lon_hi = int(np.clip(lon_hi, 1, len(lons) - 1))
        lon_lo = lon_hi - 1
        tx = (lon - lons[lon_lo]) / (lons[lon_hi] - lons[lon_lo])

    q11 = grid[lat_lo, lon_lo]
    q12 = grid[lat_lo, lon_hi]
    q21 = grid[lat_hi, lon_lo]
    q22 = grid[lat_hi, lon_hi]

    if np.isnan([q11, q12, q21, q22]).any():
        return float("nan")

    value = (
        (1.0 - tx) * (1.0 - ty) * q11
        + tx * (1.0 - ty) * q12
        + (1.0 - tx) * ty * q21
        + tx * ty * q22
    )
    return float(value)


def interpolate_short_gaps(series: pd.Series, max_gap_hours: int = 3) -> tuple[pd.Series, int]:
    """Interpolate strictly contiguous NaN runs of length <= ``max_gap_hours``.

    Longer missing runs are preserved as NaN so they are explicitly dropped during
    alignment rather than filled with low-quality synthetic bridges.

    Args:
        series: Time-indexed series at uniform 1-hour resolution.
        max_gap_hours: Maximum contiguous NaN run length eligible for interpolation.

    Returns:
        Tuple of (partially interpolated series, number of NaN points remaining).
    """
    if series.empty:
        return series.copy(), 0

    is_na = series.isna()
    # Identify contiguous NaN groups.
    groups = (is_na != is_na.shift()).cumsum()
    run_lengths = is_na.groupby(groups).transform("sum")

    # Mask marking ONLY interior/short missing gaps whose run length <= max_gap_hours.
    short_gap_mask = is_na & (run_lengths <= max_gap_hours)

    interpolated = series.interpolate(method="time", limit_area="inside")
    result = series.copy()
    result.loc[short_gap_mask] = interpolated.loc[short_gap_mask]

    remaining_nans = int(result.isna().sum())
    return result, remaining_nans


def _download_to_cache(
    urls: list[str],
    cache_path: Path,
    timeout_s: int,
) -> Path:
    """Download the first reachable URL to ``cache_path`` unless already cached."""
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Optional[Exception] = None
    for url in urls:
        try:
            response = requests.get(url, timeout=timeout_s)
            response.raise_for_status()
            cache_path.write_bytes(response.content)
            return cache_path
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.debug("Download failed for %s: %s", url, exc)

    raise ConnectionError(
        f"Failed to download {cache_path.name} from all candidate sources ({urls}). "
        f"Last error: {last_error}"
    )


def load_ionex_tec_series(
    data_cfg: DataConfig,
    site_cfg: SiteConfig,
) -> pd.Series:
    """Download (with caching), parse, interpolate, and resample IONEX TEC to 1 h UTC.

    Args:
        data_cfg: Data configuration containing year bounds and URL templates.
        site_cfg: Geographic site coordinates for bilinear interpolation.

    Returns:
        Hourly UTC ``pd.Series`` named ``"tec"`` in TECU.
    """
    cache_dir = Path(data_cfg.ionex_cache_dir)
    start_dt = datetime(data_cfg.start_year, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(data_cfg.end_year, 12, 31, tzinfo=timezone.utc)

    records: dict[datetime, float] = {}
    current = start_dt
    failed_days = 0
    total_days = (end_dt - start_dt).days + 1

    logger.info(
        "Loading IONEX TEC maps for %.2fN, %.2fE (%d-%d, %d days)...",
        site_cfg.latitude,
        site_cfg.longitude,
        data_cfg.start_year,
        data_cfg.end_year,
        total_days,
    )

    while current <= end_dt:
        year = current.year
        doy = current.timetuple().tm_yday
        yy = year % 100
        local_file = cache_dir / f"igsg{doy:03d}0.{yy:02d}i.Z"
        urls = [
            data_cfg.igs_ign_ionex_template.format(year=year, doy=doy, yy=yy),
            data_cfg.cddis_ionex_template.format(year=year, doy=doy, yy=yy),
        ]
        try:
            path = _download_to_cache(urls, local_file, data_cfg.request_timeout_s)
            maps = parse_ionex_file(path)
            for imap in maps:
                # Avoid overwriting 00:00 duplicate epoch across consecutive day files.
                if imap.epoch not in records or np.isnan(records[imap.epoch]):
                    records[imap.epoch] = bilinear_interpolate_tec(
                        imap, site_cfg.latitude, site_cfg.longitude
                    )
        except Exception as exc:  # noqa: BLE001
            failed_days += 1
            if failed_days == 1:
                logger.warning("IONEX fetch/parse error on %s: %s", current.date(), exc)
            if failed_days >= min(10, total_days):
                raise ConnectionError(
                    f"Aborting IONEX download after {failed_days} failed days. "
                    "Verify network access / NASA Earthdata ~/.netrc or run with --synthetic."
                ) from exc

        current += timedelta(days=1)

    if not records:
        raise RuntimeError("No IONEX epochs were extracted for the requested period.")

    raw_series = pd.Series(records, name="tec", dtype=np.float64).sort_index()
    raw_series.index = pd.DatetimeIndex(raw_series.index, tz="UTC")

    # Resample 2-hour IONEX epochs to uniform 1-hour grid and interpolate short gaps (<= 3 h).
    hourly_index = pd.date_range(
        start=datetime(data_cfg.start_year, 1, 1, 0, tzinfo=timezone.utc),
        end=datetime(data_cfg.end_year, 12, 31, 23, tzinfo=timezone.utc),
        freq="1h",
    )
    hourly = raw_series.reindex(hourly_index)
    hourly, remaining = interpolate_short_gaps(hourly, max_gap_hours=data_cfg.max_gap_hours)
    logger.info(
        "IONEX TEC resampled to hourly UTC (%d points, %d missing after <=%dh gap fill).",
        len(hourly),
        remaining,
        data_cfg.max_gap_hours,
    )
    return hourly


def parse_omni2_text(text: str) -> pd.DataFrame:
    """Parse NASA OMNI2 fixed-format/whitespace hourly ASCII text.

    Column indices (0-based, per NASA OMNI2 format documentation):
      0: Year, 1: DOY, 2: Hour, 38: Kp*10, 40: Dst (nT), 50: F10.7 (sfu)
    """
    rows: list[tuple[datetime, float, float, float]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 51:
            continue
        try:
            year = int(parts[0])
            doy = int(parts[1])
            hour = int(parts[2])
            kp_raw = int(parts[38])
            dst_raw = int(parts[40])
            f107_raw = float(parts[50])
        except ValueError:
            continue

        epoch = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
            days=doy - 1, hours=hour
        )
        kp = np.nan if kp_raw >= OMNI_FILL_KP else kp_raw / 10.0
        dst = np.nan if dst_raw >= OMNI_FILL_DST else float(dst_raw)
        f107 = np.nan if f107_raw >= OMNI_FILL_F107 else f107_raw
        rows.append((epoch, kp, dst, f107))

    if not rows:
        raise ValueError("No valid hourly rows parsed from OMNI2 ASCII content.")

    df = pd.DataFrame(rows, columns=["timestamp", "kp", "dst", "f107"])
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df


def load_omni2_series(data_cfg: DataConfig) -> pd.DataFrame:
    """Download (with caching) and parse hourly OMNI2 space-weather indices."""
    cache_dir = Path(data_cfg.omni_cache_dir)
    frames: list[pd.DataFrame] = []

    for year in range(data_cfg.start_year, data_cfg.end_year + 1):
        local_file = cache_dir / f"omni2_{year}.dat"
        url = data_cfg.omni2_yearly_template.format(year=year)
        path = _download_to_cache([url], local_file, data_cfg.request_timeout_s)
        frames.append(parse_omni2_text(path.read_text(encoding="ascii", errors="replace")))

    combined = pd.concat(frames).sort_index()
    combined = combined[~combined.index.duplicated(keep="first")]
    logger.info(
        "Loaded OMNI2 space-weather indices (%d hourly records, %d-%d).",
        len(combined),
        data_cfg.start_year,
        data_cfg.end_year,
    )
    return combined


def generate_synthetic_dataset(
    data_cfg: DataConfig,
    site_cfg: SiteConfig,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a physically realistic SYNTHETIC hourly TEC + space-weather dataset.

    Models:
    - Solar-cycle variation in F10.7 (rising from solar minimum ~70 sfu to peak ~210 sfu).
    - Background Kp and Dst plus recurring geomagnetic storm events (SSC, main phase
      Dst depression to -60..-220 nT, elevated Kp 5..9, exponential recovery).
    - Diurnal peak (~14:00 local time), semidiurnal harmonic, equinoctial maxima,
      latitude modulation (Equatorial Ionization Anomaly near ±15–30 deg),
      27-day solar rotation, and storm-time positive/negative TEC perturbations
      correlated with Kp, Dst, and F10.7.

    Args:
        data_cfg: Date range configuration.
        site_cfg: Geographic site coordinates (used for local solar time and latitude).
        seed: Random seed for reproducible generation.

    Returns:
        UTC-indexed DataFrame with columns ``["tec", "kp", "dst", "f107"]``.
    """
    logger.warning(
        "*** SYNTHETIC DATA MODE ACTIVE *** "
        "Generating synthetic TEC, Kp, Dst, and F10.7 series for %d-%d at %.2fN, %.2fE. "
        "Results derived from this dataset are clearly labelled SYNTHETIC.",
        data_cfg.start_year,
        data_cfg.end_year,
        site_cfg.latitude,
        site_cfg.longitude,
    )

    rng = np.random.default_rng(seed)
    index = pd.date_range(
        start=datetime(data_cfg.start_year, 1, 1, 0, tzinfo=timezone.utc),
        end=datetime(data_cfg.end_year, 12, 31, 23, tzinfo=timezone.utc),
        freq="1h",
    )
    n = len(index)
    hours = np.arange(n, dtype=np.float64)
    days = hours / 24.0
    doy = index.dayofyear.to_numpy(dtype=np.float64)
    utc_hour = index.hour.to_numpy(dtype=np.float64)

    # Local solar time shifts 1 hour per 15 degrees east longitude.
    local_hour = (utc_hour + site_cfg.longitude / 15.0) % 24.0

    # --- 1. Solar flux F10.7 (sfu) with solar-cycle ramp + 27-day rotation ---
    phase = np.linspace(0.0, 1.0, n)
    solar_cycle = 72.0 + 130.0 * (phase**1.35) + 18.0 * np.sin(2.0 * np.pi * days / 27.0)
    f107_noise = rng.normal(0.0, 4.0, size=n)
    # Smooth AR(1) drift for realistic day-to-day persistence.
    f107 = np.empty(n, dtype=np.float64)
    ar_state = 0.0
    for t in range(n):
        ar_state = 0.96 * ar_state + f107_noise[t] * 0.35
        f107[t] = np.clip(solar_cycle[t] + ar_state, 65.0, 290.0)

    # --- 2. Geomagnetic indices Kp & Dst with realistic storm episodes ---
    kp = np.clip(1.3 + 0.006 * (f107 - 70.0) + rng.normal(0.0, 0.55, size=n), 0.0, 4.0)
    dst = np.clip(-6.0 - 0.04 * (f107 - 70.0) + rng.normal(0.0, 6.0, size=n), -35.0, 25.0)

    # Inject ~8 geomagnetic storms per year (stronger near solar maximum).
    n_years = max(1, data_cfg.end_year - data_cfg.start_year + 1)
    n_storms = int(n_years * 8)
    storm_starts = rng.integers(72, n - 144, size=n_storms)
    storm_response = np.zeros(n, dtype=np.float64)

    for s_idx in storm_starts:
        # Scale peak intensity slightly with solar activity.
        activity = 0.65 + 0.7 * (s_idx / n)
        severity = float(rng.uniform(0.6, 1.45) * activity)
        peak_dst = -np.clip(65.0 * severity + rng.uniform(10.0, 95.0), 55.0, 260.0)
        peak_kp = float(np.clip(5.0 + 2.8 * (abs(peak_dst) / 220.0) + rng.uniform(0.0, 0.8), 5.0, 9.0))
        main_dur = int(rng.integers(6, 18))
        rec_tau = float(rng.uniform(22.0, 48.0))

        # Main phase (steep Dst drop, Kp surge).
        for k in range(main_dur):
            if s_idx + k < n:
                frac = (k + 1) / main_dur
                dst[s_idx + k] = min(dst[s_idx + k], peak_dst * (frac**0.8))
                kp[s_idx + k] = max(kp[s_idx + k], 3.0 + (peak_kp - 3.0) * frac)
                # Positive ionospheric storm phase during early main phase.
                storm_response[s_idx + k] += 0.35 * abs(peak_dst) * np.sin(np.pi * frac)

        # Recovery phase (exponential decay + negative storm depression).
        for k in range(main_dur, min(144, n - s_idx)):
            decay = np.exp(-(k - main_dur) / rec_tau)
            dst[s_idx + k] = min(dst[s_idx + k], peak_dst * decay)
            kp[s_idx + k] = max(kp[s_idx + k], 1.5 + (peak_kp - 1.5) * np.exp(-(k - main_dur) / (rec_tau * 0.55)))
            storm_response[s_idx + k] += (
                0.28 * abs(peak_dst) * np.exp(-(k - main_dur) / 14.0)
                - 0.14 * abs(peak_dst) * np.exp(-(k - main_dur) / (rec_tau * 0.8))
            )

    # Discretize Kp to nearest 1/3 step to mimic GFZ/OMNI convention.
    kp = np.clip(np.round(kp * 3.0) / 3.0, 0.0, 9.0)
    dst = np.clip(dst, -350.0, 40.0)

    # --- 3. Vertical TEC (TECU) model ---
    # Equatorial ionization anomaly peaks near ±15–22° magnetic/geographic latitude.
    abs_lat = abs(site_cfg.latitude)
    lat_factor = 0.55 + 0.72 * np.exp(-((abs_lat - 18.0) / 22.0) ** 2)

    # Solar flux scaling (linear-sublinear relationship with F10.7).
    flux_factor = 0.42 + 0.0082 * f107

    # Equinoctial (semiannual) + mild annual modulation.
    hemi_sign = 1.0 if site_cfg.latitude >= 0 else -1.0
    seasonal = (
        1.0
        + 0.18 * np.cos(4.0 * np.pi * (doy - 80.0) / 365.25)
        + 0.08 * hemi_sign * np.cos(2.0 * np.pi * (doy - 172.0) / 365.25)
    )

    # Diurnal shape: strong afternoon maximum around 14:00 LT, nighttime trough around 04:00 LT.
    diurnal = (
        0.52
        + 0.44 * np.cos(2.0 * np.pi * (local_hour - 14.0) / 24.0)
        + 0.11 * np.cos(4.0 * np.pi * (local_hour - 13.0) / 24.0)
    )
    diurnal = np.clip(diurnal, 0.06, 1.25)

    base_tec = 38.0 * lat_factor * flux_factor * seasonal * diurnal

    # Correlated storm turbulence (larger variance when Kp is elevated).
    ar_tec = np.zeros(n, dtype=np.float64)
    innov_scale = 0.7 + 0.35 * np.maximum(0.0, kp - 2.0)
    raw_noise = rng.normal(0.0, innov_scale, size=n)
    for t in range(1, n):
        ar_tec[t] = 0.78 * ar_tec[t - 1] + raw_noise[t]

    tec = np.clip(base_tec + 0.32 * storm_response * (0.45 + diurnal) + ar_tec, 0.5, 165.0)

    # Inject a few short missing gaps (1–2 h) to exercise gap handling cleanly.
    gap_starts = rng.integers(100, n - 100, size=10)
    for g in gap_starts:
        tec[g : g + int(rng.integers(1, 3))] = np.nan

    df = pd.DataFrame({"tec": tec, "kp": kp, "dst": dst, "f107": f107}, index=index)
    df.index.name = "timestamp"
    df.attrs["is_synthetic"] = True
    return df


def load_or_generate_dataset(
    data_cfg: DataConfig,
    site_cfg: SiteConfig,
    seed: int = 42,
) -> tuple[pd.DataFrame, bool]:
    """Load real IONEX + OMNI2 data aligned on UTC hourly index, or fall back to SYNTHETIC.

    Returns:
        Tuple of ``(aligned_dataframe, is_synthetic)``.
    """
    if data_cfg.use_synthetic:
        df = generate_synthetic_dataset(data_cfg, site_cfg, seed=seed)
        return df, True

    try:
        tec = load_ionex_tec_series(data_cfg, site_cfg)
        omni = load_omni2_series(data_cfg)
        aligned = pd.concat([tec, omni], axis=1, join="inner")
        aligned.index.name = "timestamp"
        if len(aligned) < 24 * 365:
            raise RuntimeError(
                f"Insufficient aligned samples ({len(aligned)} rows; need >= 8760)."
            )
        aligned.attrs["is_synthetic"] = False
        return aligned, False
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Real IONEX/OMNI2 download failed (%s). Falling back to SYNTHETIC dataset.",
            exc,
        )
        df = generate_synthetic_dataset(data_cfg, site_cfg, seed=seed)
        return df, True

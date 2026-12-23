# Ionospheric TEC Prediction with PyTorch BiLSTM

End-to-end, reproducible Python project that predicts vertical ionospheric **Total Electron Content (TEC, in TECU)** at 1 h, 3 h, and 6 h horizons using a stacked **Bidirectional LSTM (BiLSTM)** in **PyTorch**, incorporating space-weather drivers (`Kp`, `Dst`, `F10.7`) and cyclic calendar features. Performance is evaluated separately under **Quiet**, **Moderate**, and **Disturbed** geomagnetic conditions to support real-time GNSS positioning reliability.

## Framework Choice

**PyTorch** is used for clean explicit control over the training loop, gradient clipping, deterministic seeding, GPU/CPU selection, checkpointing, and direct tensor inference in `predict.py`.

## Repository Layout

```text
tec_bilstm/
├── config.py              # Hyperparameters, site coords, horizons, thresholds
├── data_download.py       # IONEX/OMNI2 download, bilinear interpolation, SYNTHETIC fallback
├── preprocessing.py       # Gap handling (<=3h), cyclic features, leak-free scaling, sequences
├── model.py               # Stacked BiLSTM, UniLSTM baseline, Persistence & Climatology
├── train.py               # PyTorch training loop, callbacks, checkpointing
├── evaluate.py            # RMSE, MAE, MAPE, Pearson r, condition breakdown, PNG plots
├── predict.py             # Real-time predict(input_window) function and CLI
├── main.py                # End-to-end CLI pipeline
├── requirements.txt       # Python dependencies
├── README.md              # Setup, run instructions, expected results
└── tests/
    └── test_pipeline.py   # pytest unit tests (parser, leakage, sequences, metrics)
```

## Setup

```bash
cd tec_bilstm
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Real Data Notes (Optional)

- **IGS IONEX** maps are fetched first from the public IGN mirror (`igs.ign.fr`) with automatic fallback to NASA **CDDIS** (which requires free Earthdata credentials configured in `~/.netrc`).
- **OMNI2** hourly space-weather indices (`Kp`, `Dst`, `F10.7`) are downloaded from NASA SPDF (`spdf.gsfc.nasa.gov`).
- If any download fails or `--synthetic` is supplied, the project automatically switches to a physically realistic **SYNTHETIC** generator clearly labelled in logs, tables, JSON metadata, and figures.

## Run Tests

```bash
pytest -v
```

## Run the Pipeline

Fast end-to-end run using clearly labelled synthetic data (default site: `28.6N, 77.2E`):

```bash
python main.py --synthetic --horizon 1 3 6 --site-lat 28.6 --site-lon 77.2 --epochs 60
```

Attempt real IGS IONEX + NASA OMNI2 download (2018–2024, spanning solar minimum through Solar Cycle 25 peak):

```bash
python main.py --horizon 1 3 6 --site-lat 28.6 --site-lon 77.2 --start-year 2018 --end-year 2024
```

Real-time inference CLI (expects JSON/NPY shape `(24, 8)` or `(N, 24, 8)` matching `[tec, kp, dst, f107, hour_sin, hour_cos, doy_sin, doy_cos]`):

```bash
python predict.py --input sample_window.npy --model-dir outputs
```

## Outputs Generated in `outputs/`

- `bilstm_model.pt` / `lstm_model.pt` — best-validation PyTorch checkpoints
- `bilstm_history.json` / `lstm_history.json` — loss and learning-rate traces
- `feature_scaler.joblib` / `target_scaler.joblib` — train-only fitted scalers
- `config.json` — full experiment metadata (including `is_synthetic` flag)
- `metrics.csv` / `metrics.md` — RMSE, MAE, MAPE, Pearson r by model, horizon, and condition
- `loss_curves.png` — train vs validation MSE loss curves
- `timeseries_storm_vs_quiet.png` — observed vs predicted TEC during storm & quiet periods with Kp/Dst
- `scatter_pred_vs_obs.png` — predicted vs observed scatter with 1:1 line colored by condition

## Expected Results (Guidance)

Typical single-station low/mid-latitude (e.g. `28.6N, 77.2E`) performance at `+1h / +3h / +6h` horizons:

| Condition | BiLSTM RMSE (TECU) | Expected Behavior vs Baselines |
| :--- | :---: | :--- |
| Quiet (`Kp < 3`, `Dst > -30`) | ~1.2–3.5 | High Pearson `r` (>0.96); clearly beats Persistence at +3h/+6h and beats Climatology across all horizons. |
| Moderate | ~2.0–5.0 | BiLSTM retains sharper phase tracking than UniLSTM as geomagnetic forcing rises. |
| Disturbed (`Kp >= 5` or `Dst <= -50`) | ~4.0–12.0+ | Absolute errors increase during sharp positive/negative storm phases; BiLSTM substantially reduces lag relative to Climatology and Persistence. |

For single-frequency L1 GNSS receivers (`1575.42 MHz`), each **1 TECU** error translates to roughly **0.162 m** of unmodelled ionospheric range delay at zenith (larger at low satellite elevation angles).

# Does an ECG MI alert stay reliable in new settings?

CPH 100 final project.

## Research question

Does an ECG myocardial infarction (MI) alert, set to catch 95% of MIs during
development, stay reliable across devices, sites and patient groups, and does
simple recalibration restore it when it doesn't?

**Reliability (fixed before testing):** at the development threshold,
sensitivity stays within 5 points of 95% and the share of ECGs flagged stays
within an agreed range of the development rate.

## Data

PTB-XL 1.0.3 from PhysioNet. See `data/README.md` for download steps.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Pipeline

Run every script from the repo root, in order.

| Script | What it does | Outputs |
|---|---|---|
| `scripts/01_eda_metadata.py` | Profiles patients, MI cases, sites, devices | `outputs/eda/` |
| `scripts/02_prepare_signals.py` | Loads 100 Hz ECGs, builds train/val/test arrays | `data/processed/` |
| `scripts/03_train.py` | Trains the 1D ResNet and logistic baseline | `outputs/models/`, `outputs/predictions/` |
| `scripts/04_evaluate.py` | Fixed-threshold reliability by group, held-out tests | `outputs/tables/`, `outputs/figures/` |
| `scripts/05_recalibrate.py` | Threshold re-selection and Platt scaling | `outputs/tables/`, `outputs/figures/` |

```bash
python scripts/01_eda_metadata.py --ptbxl_dir data/ptb-xl-1.0.3
```

## Folders

- `scripts/` analysis code
- `data/` raw and processed data (not committed)
- `outputs/` tables, figures and predictions (models not committed)
- `report/` write-up drafts
- `poster/` poster files

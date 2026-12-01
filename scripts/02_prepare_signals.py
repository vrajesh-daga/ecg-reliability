"""
02_prepare_signals.py  -  Step 2 of the ECG reliability project (CPH 100)

What this does
--------------
Turns PTB-XL into files the models can train on:

  data/processed/X_100hz.npy   every ECG as numbers: shape (n_ecgs, 1000, 12)
                               = 10 seconds x 100 samples per second x 12 leads
  data/processed/meta.csv      one row per ECG, same order as X: label, fold,
                               site, device, age, sex, label quality, ...
  data/processed/features.csv  simple summary features for the logistic
                               regression baseline

It also checks whether any patient has ECGs at more than one site. Those
patients must never be in training when one of their sites is held out,
otherwise the "unseen site" test would contain people the model has seen.

Run from the repo root (takes a few minutes: it reads ~21,800 files)
----------------------------------------------------------------------
  python scripts/02_prepare_signals.py --ptbxl_dir data/ptb-xl-1.0.3

The .npy file is about 1 GB and is NOT committed to GitHub (see .gitignore).
"""

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("data/processed")
TABLE_DIR = Path("outputs/tables")
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
N_SAMPLES = 1000  # 10 seconds at 100 Hz


def build_metadata(ptbxl_dir: Path) -> pd.DataFrame:
    db = pd.read_csv(ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    st = pd.read_csv(ptbxl_dir / "scp_statements.csv", index_col=0)
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)

    mi_codes = set(st.index[(st["diagnostic"] == 1) & (st["diagnostic_class"] == "MI")])

    # Label: 1 if the ECG has ANY MI statement (standard PTB-XL definition).
    # This does not separate a current heart attack from an old one.
    db["mi"] = db["scp_codes"].apply(lambda c: int(bool(mi_codes & set(c))))

    # Was the MI call certain? PTB-XL stores a likelihood per statement
    # (100 = certain). Used later for a "certain labels only" check.
    db["mi_certain"] = db["scp_codes"].apply(
        lambda c: int(any(v == 100 for k, v in c.items() if k in mi_codes))
    )

    age = db["age"].where(db["age"] < 300, 90)  # ages > 89 are stored as 300
    db["age_capped"] = age
    db["age_group"] = pd.cut(age, [0, 40, 60, 75, 200], labels=["<40", "40-59", "60-74", "75+"], right=False)
    db["device"] = db["device"].astype(str).str.split().str.join(" ")
    db["site"] = db["site"].fillna(-1).astype(int)  # -1 = site not recorded

    q_cols = [c for c in ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"] if c in db]
    db["signal_issue"] = db[q_cols].notna().any(axis=1).astype(int)
    db["validated_by_human"] = db["validated_by_human"].astype(bool).astype(int)

    # Patients recorded at more than one site (see docstring).
    sites_per_patient = db.groupby("patient_id")["site"].nunique()
    db["multi_site_patient"] = db["patient_id"].map(sites_per_patient > 1).astype(int)

    keep = [
        "patient_id", "strat_fold", "site", "device", "mi", "mi_certain", "age_capped",
        "age_group", "sex", "signal_issue", "validated_by_human", "multi_site_patient", "filename_lr",
    ]
    return db[keep].reset_index()


def load_signals(meta: pd.DataFrame, ptbxl_dir: Path) -> None:
    import wfdb

    out_path = OUT_DIR / "X_100hz.npy"
    # Write straight to disk one ECG at a time, so we never need ~1 GB of RAM
    # for an intermediate list.
    X = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(len(meta), N_SAMPLES, 12))
    for i, rel_path in enumerate(meta["filename_lr"]):
        signal, info = wfdb.rdsamp(str(ptbxl_dir / rel_path))
        # Put the leads in the same fixed order for every ECG.
        names = [s.upper() for s in info["sig_name"]]
        sig = signal[:N_SAMPLES, [names.index(l) for l in LEADS]]
        # A few recordings contain missing samples; treat them as 0 mV.
        X[i] = np.nan_to_num(sig, nan=0.0)
        if (i + 1) % 2000 == 0:
            print(f"  loaded {i + 1}/{len(meta)} ECGs")
    X.flush()
    print(f"Saved {out_path}  shape={X.shape}")


def baseline_features(meta: pd.DataFrame) -> pd.DataFrame:
    """Simple per-lead summaries for the logistic regression baseline.

    Plain English: instead of the full waveform, the baseline only sees a few
    numbers per lead (average, spread, highest and lowest value) plus age and
    sex. If the deep model barely beats this, the waveform shape adds little.
    """
    X = np.load(OUT_DIR / "X_100hz.npy", mmap_mode="r")
    feats = {"ecg_id": meta["ecg_id"].values,
             "age": meta["age_capped"].fillna(meta["age_capped"].median()).values,
             "sex": meta["sex"].values}
    chunk = 2000
    stats = {f"{s}_{l}": [] for s in ["mean", "std", "min", "max"] for l in LEADS}
    for start in range(0, len(meta), chunk):
        x = np.asarray(X[start:start + chunk])
        for j, lead in enumerate(LEADS):
            stats[f"mean_{lead}"].append(x[:, :, j].mean(axis=1))
            stats[f"std_{lead}"].append(x[:, :, j].std(axis=1))
            stats[f"min_{lead}"].append(x[:, :, j].min(axis=1))
            stats[f"max_{lead}"].append(x[:, :, j].max(axis=1))
    for k, v in stats.items():
        feats[k] = np.concatenate(v)
    return pd.DataFrame(feats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptbxl_dir", type=Path, required=True)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    meta = build_metadata(args.ptbxl_dir)
    meta.to_csv(OUT_DIR / "meta.csv", index=False)
    print(f"Saved {OUT_DIR / 'meta.csv'}  ({len(meta)} ECGs, {meta['mi'].sum()} MI)")

    n_multi = meta.loc[meta["multi_site_patient"] == 1, "patient_id"].nunique()
    print(f"Patients with ECGs at more than one site: {n_multi} "
          f"({meta['multi_site_patient'].sum()} ECGs). These are removed from training "
          f"whenever one of their sites is held out.")

    print("Loading waveforms (this takes a few minutes)...")
    load_signals(meta, args.ptbxl_dir)

    feats = baseline_features(meta)
    feats.to_csv(OUT_DIR / "features.csv", index=False)
    print(f"Saved {OUT_DIR / 'features.csv'}  ({feats.shape[1] - 1} features)")

    # Site summary used to pick held-out sites.
    summ = meta.groupby("site").agg(ecgs=("mi", "size"), mi_cases=("mi", "sum"),
                                    pct_human_validated=("validated_by_human", "mean")).reset_index()
    summ["pct_human_validated"] = (100 * summ["pct_human_validated"]).round(1)
    summ.to_csv(TABLE_DIR / "site_summary.csv", index=False)
    print("\nSites (-1 = not recorded)\n", summ.to_string(index=False))


if __name__ == "__main__":
    main()

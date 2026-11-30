"""
01_eda_metadata.py  -  Step 1 of the ECG reliability project (CPH 100)

What this does
--------------
Reads ONLY the PTB-XL metadata (no ECG waveforms, no GPU needed) and answers:
  - Who is in the dataset (age, sex, site, device, recording year)?
  - How many ECGs carry an MI label, overall and in each subgroup?
  - Which sites / devices / years have enough MI cases to test on later?

Run
---
  python 01_eda_metadata.py --ptbxl_dir /path/to/ptb-xl-1.0.3

The folder must contain ptbxl_database.csv and scp_statements.csv
(both come with the PhysioNet download).

Outputs (all saved under outputs/eda/)
--------------------------------------
  tables/overview.csv          dataset-level counts
  tables/mi_by_<group>.csv     ECGs, patients, MI cases and MI rate per subgroup
  figures/*.png                one bar chart per subgroup
"""

import argparse
import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files without needing a screen
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = Path("outputs/eda")
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

# A subgroup needs at least this many MI cases before we treat its
# sensitivity as meaningful. With 30 positives, one extra miss moves
# sensitivity by about 3 points, so smaller groups give very noisy estimates.
MIN_MI_CASES = 30


def load_metadata(ptbxl_dir: Path) -> pd.DataFrame:
    db = pd.read_csv(ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(ptbxl_dir / "scp_statements.csv", index_col=0)

    # scp_codes is stored as text like "{'IMI': 100.0, 'SR': 0.0}".
    # literal_eval turns it back into a Python dictionary.
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)

    # Codes whose diagnostic superclass is MI (e.g. IMI, AMI, ASMI).
    mi_codes = set(
        statements.index[
            (statements["diagnostic"] == 1) & (statements["diagnostic_class"] == "MI")
        ]
    )

    # An ECG counts as MI if ANY of its codes is an MI code. This matches the
    # standard PTB-XL superclass benchmark, which ignores the likelihood value.
    # NOTE: this label does not separate an acute MI from an old one.
    db["mi"] = db["scp_codes"].apply(lambda codes: int(bool(mi_codes & set(codes))))

    # Recording year. PTB-XL shifts each patient's dates by a random offset,
    # so treat years as approximate and check the offset size in the docs
    # before making any claim about change over time.
    db["year"] = pd.to_datetime(db["recording_date"], errors="coerce").dt.year

    # Age groups. Ages above 89 are stored as 300 for privacy, so cap them.
    age = db["age"].where(db["age"] < 300, 90)
    db["age_group"] = pd.cut(
        age, bins=[0, 40, 60, 75, 200], labels=["<40", "40-59", "60-74", "75+"], right=False
    )

    # Sex is coded 0/1 in PTB-XL. Confirm which code means male in the
    # dataset documentation before labeling it on a figure.
    db["sex_code"] = db["sex"]

    # Signal-quality flag: True if any noise or electrode problem was noted.
    quality_cols = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
    present = [c for c in quality_cols if c in db.columns]
    db["any_signal_issue"] = db[present].notna().any(axis=1) if present else pd.NA

    return db


def summarize_by(db: pd.DataFrame, group: str) -> pd.DataFrame:
    summary = (
        db.groupby(group, observed=True, dropna=False)
        .agg(
            ecgs=("mi", "size"),
            patients=("patient_id", "nunique"),
            mi_cases=("mi", "sum"),
        )
        .reset_index()
    )
    # MI rate = share of ECGs in this group labeled MI. If it differs a lot
    # between groups, a fixed threshold will produce very different alert
    # volumes, even when the model itself works equally well.
    summary["mi_rate"] = (summary["mi_cases"] / summary["ecgs"]).round(3)
    summary["enough_mi_to_test"] = summary["mi_cases"] >= MIN_MI_CASES
    return summary.sort_values("ecgs", ascending=False)


def plot_summary(summary: pd.DataFrame, group: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    # Missing values (e.g. no site recorded) get their own "missing" bar.
    labels = summary[group].astype(object).where(summary[group].notna(), "missing").astype(str).tolist()
    ax.bar(labels, summary["mi_cases"], color="#2a78d6", label="MI cases")
    ax.bar(
        labels,
        summary["ecgs"] - summary["mi_cases"],
        bottom=summary["mi_cases"],
        color="#c3c2b7",
        label="Other ECGs",
    )
    ax.axhline(MIN_MI_CASES, color="#e34948", linestyle="--", linewidth=1)
    ax.set_title(f"[EDA] ECGs and MI cases by {group}")
    ax.set_ylabel("Number of ECGs")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"mi_by_{group}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptbxl_dir", type=Path, required=True)
    args = parser.parse_args()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    db = load_metadata(args.ptbxl_dir)

    overview = pd.DataFrame(
        {
            "ecgs": [len(db)],
            "patients": [db["patient_id"].nunique()],
            "mi_cases": [db["mi"].sum()],
            "mi_rate": [round(db["mi"].mean(), 3)],
            "sites": [db["site"].nunique()],
            "devices": [db["device"].nunique()],
        }
    )
    overview.to_csv(TABLE_DIR / "overview.csv", index=False)
    print("Overview\n", overview.to_string(index=False), "\n")

    for group in ["site", "device", "year", "age_group", "sex_code", "any_signal_issue", "strat_fold"]:
        summary = summarize_by(db, group)
        summary.to_csv(TABLE_DIR / f"mi_by_{group}.csv", index=False)
        usable = int(summary["enough_mi_to_test"].sum())
        print(f"{group}: {len(summary)} groups, {usable} with at least {MIN_MI_CASES} MI cases")
        if group not in ("strat_fold",):
            plot_summary(summary.head(15), group)

    print(f"\nTables saved to {TABLE_DIR}, figures to {FIG_DIR}")


if __name__ == "__main__":
    main()

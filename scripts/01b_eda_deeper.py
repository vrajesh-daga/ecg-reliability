"""
01b_eda_deeper.py  -  Step 1b of the ECG reliability project (CPH 100)

What this does
--------------
Builds on 01_eda_metadata.py with the checks that decide how we interpret the
model results later. Still metadata only (plus one example ECG plot), so no GPU.

  A. Do device and site overlap?            -> b_device_by_site.csv, figure
  B. Does age/sex explain MI differences?   -> b_table1_by_device.csv, b_table1_by_site.csv
  C. Enough MI cases in the TEST fold?      -> b_testfold_mi_counts.csv
  D. Does label quality differ by device?   -> columns in Table 1, figure
  E. What are the non-MI ECGs?              -> b_nonmi_composition_by_device.csv, figure
  F. Which MI subtypes appear where?        -> b_mi_subtypes_by_device.csv, figure
  G. Patients with several ECGs, pacemakers -> b_other_checks.txt
  H. MI rate by group with 95% CIs          -> b_mi_rate_with_ci.png (main EDA figure)
  I. Example MI vs normal ECG               -> b_example_ecgs.png

Run from the repo root
----------------------
  python scripts/01b_eda_deeper.py --ptbxl_dir data/ptb-xl-1.0.3

Outputs go to outputs/eda/tables/ and outputs/eda/figures/ (files start with "b_").
"""

import argparse
import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TABLE_DIR = Path("outputs/eda/tables")
FIG_DIR = Path("outputs/eda/figures")

# Groups smaller than this are left out of tables and figures, because their
# percentages swing wildly from a handful of ECGs.
MIN_GROUP_ECGS = 100

# Same rule as script 01: below 30 MI cases, sensitivity is too noisy to trust.
MIN_MI_CASES = 30

# The test fold recommended by PTB-XL (highest label quality).
TEST_FOLD = 10

BLUE = "#2a78d6"
INK = "#3d3d3a"
GRID = "#e1e0d9"

plt.rcParams.update(
    {
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titlesize": 12,
        "font.size": 10,
    }
)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load(ptbxl_dir: Path):
    db = pd.read_csv(ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    st = pd.read_csv(ptbxl_dir / "scp_statements.csv", index_col=0)
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)

    diag = st[st["diagnostic"] == 1]
    code_to_class = diag["diagnostic_class"].to_dict()        # e.g. IMI -> MI
    code_to_subclass = diag["diagnostic_subclass"].to_dict()  # e.g. IMI -> IMI
    mi_codes = {c for c, k in code_to_class.items() if k == "MI"}

    # Diagnostic superclasses present on each ECG (an ECG can have several).
    db["superclasses"] = db["scp_codes"].apply(
        lambda codes: sorted({code_to_class[c] for c in codes if c in code_to_class})
    )
    db["mi"] = db["superclasses"].apply(lambda s: int("MI" in s))

    # MI subtypes on each MI ECG (e.g. inferior "IMI", anterior "AMI").
    db["mi_subclasses"] = db["scp_codes"].apply(
        lambda codes: sorted({code_to_subclass[c] for c in codes if c in mi_codes})
    )

    # How confident the cardiologist was in the MI statement. PTB-XL stores a
    # likelihood per code (100 = certain; 0 = not recorded). We keep the
    # highest MI likelihood on each MI ECG.
    db["mi_likelihood"] = db["scp_codes"].apply(
        lambda codes: max([v for c, v in codes.items() if c in mi_codes], default=np.nan)
    )

    age = db["age"].where(db["age"] < 300, 90)  # ages > 89 are stored as 300
    db["age_capped"] = age
    db["age_group"] = pd.cut(
        age, bins=[0, 40, 60, 75, 200], labels=["<40", "40-59", "60-74", "75+"], right=False
    )
    db["device"] = db["device"].astype(str).str.split().str.join(" ")  # tidy spacing
    db["site_label"] = db["site"].apply(lambda s: "missing" if pd.isna(s) else f"site {int(s)}")

    q_cols = [c for c in ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"] if c in db]
    db["any_signal_issue"] = db[q_cols].notna().any(axis=1).map({True: "issue noted", False: "clean"})
    return db


def wilson_ci(k, n, z=1.96):
    """95% confidence interval for a proportion k/n.

    Plain English: if the true MI rate in a group were outside this range, it
    would be unusual to see the MI rate we observed. Wilson's method behaves
    well for small groups and rates near 0% or 100%, unlike the simple
    "rate +/- 1.96 * standard error" formula.
    """
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


# ----------------------------------------------------------------------------
# A. Device x site overlap
# ----------------------------------------------------------------------------
def device_by_site(db):
    ct = pd.crosstab(db["device"], db["site_label"])
    ct = ct.loc[ct.sum(axis=1) >= MIN_GROUP_ECGS, ct.sum(axis=0) >= MIN_GROUP_ECGS]
    ct.to_csv(TABLE_DIR / "b_device_by_site.csv")

    # Share of each device's ECGs that came from its single most common site.
    # Near 100% means device and site are essentially the same variable.
    top_share = (ct.max(axis=1) / ct.sum(axis=1)).round(3).rename("share_from_main_site")
    top_share.to_csv(TABLE_DIR / "b_device_main_site_share.csv")

    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(1.2 * pct.shape[1] + 3, 0.45 * pct.shape[0] + 1.5))
    im = ax.imshow(pct.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(pct.shape[1]), pct.columns)
    ax.set_yticks(range(pct.shape[0]), pct.index)
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            v = pct.values[i, j]
            if v >= 1:
                ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if v > 60 else INK)
    ax.set_title("[EDA] Where each device's ECGs were recorded (% of device row)")
    fig.colorbar(im, ax=ax, fraction=0.03, label="% of device's ECGs")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "b_device_by_site.png", dpi=200)
    plt.close(fig)
    return top_share


# ----------------------------------------------------------------------------
# B + D. Table 1: who is in each group, and how good are the labels
# ----------------------------------------------------------------------------
def table1(db, group):
    test = db[db["strat_fold"] == TEST_FOLD]
    rows = []
    for g, sub in db.groupby(group, observed=True):
        if len(sub) < MIN_GROUP_ECGS:
            continue
        mi = sub[sub["mi"] == 1]
        rows.append(
            {
                group: g,
                "ecgs": len(sub),
                "patients": sub["patient_id"].nunique(),
                "median_age": sub["age_capped"].median(),
                "pct_sex_code_1": round(100 * (sub["sex"] == 1).mean(), 1),
                "mi_cases": int(sub["mi"].sum()),
                "mi_rate_pct": round(100 * sub["mi"].mean(), 1),
                "mi_cases_in_test_fold": int(test.loc[test[group] == g, "mi"].sum()),
                # Label quality: was a person involved, and was the MI call certain?
                "pct_human_validated": round(100 * sub["validated_by_human"].astype(bool).mean(), 1),
                "pct_second_opinion": round(100 * sub["second_opinion"].astype(bool).mean(), 1),
                "pct_mi_labels_certain": round(100 * (mi["mi_likelihood"] == 100).mean(), 1)
                if len(mi) else np.nan,
                "pct_signal_issue": round(100 * (sub["any_signal_issue"] == "issue noted").mean(), 1),
            }
        )
    t = pd.DataFrame(rows).sort_values("ecgs", ascending=False)
    t.to_csv(TABLE_DIR / f"b_table1_by_{group}.csv", index=False)
    return t


def plot_label_quality(t1_device):
    t = t1_device.sort_values("ecgs")
    fig, axes = plt.subplots(1, 3, figsize=(12, 0.4 * len(t) + 1.8), sharey=True)
    cols = [
        ("pct_human_validated", "% validated by a person"),
        ("pct_second_opinion", "% with second opinion"),
        ("pct_mi_labels_certain", "% of MI labels at 100% likelihood"),
    ]
    for ax, (col, label) in zip(axes, cols):
        ax.barh(t["device"], t[col], color=BLUE, height=0.55)
        ax.set_xlim(0, 100)
        ax.set_xlabel(label)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        for y, v in enumerate(t[col]):
            if pd.notna(v):
                ax.text(v + 1.5, y, f"{v:.0f}", va="center", fontsize=8, color=INK)
    fig.suptitle("[EDA] Label quality by device: does it differ enough to confuse model results?")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "b_label_quality_by_device.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# C. MI cases per subgroup in the test fold
# ----------------------------------------------------------------------------
def testfold_counts(db):
    test = db[db["strat_fold"] == TEST_FOLD]
    parts = []
    for group in ["device", "site_label", "age_group", "sex", "any_signal_issue"]:
        s = test.groupby(group, observed=True).agg(ecgs=("mi", "size"), mi_cases=("mi", "sum")).reset_index()
        s = s.rename(columns={group: "group_value"})
        s.insert(0, "grouping", group)
        parts.append(s)
    out = pd.concat(parts, ignore_index=True)
    out["group_value"] = out["group_value"].astype(str)
    out["enough_mi_to_test"] = out["mi_cases"] >= MIN_MI_CASES
    out.to_csv(TABLE_DIR / "b_testfold_mi_counts.csv", index=False)
    return out


# ----------------------------------------------------------------------------
# E + F. What the non-MI ECGs are, and which MI subtypes appear
# ----------------------------------------------------------------------------
def share_heatmap(df, title, fname, cbar_label):
    fig, ax = plt.subplots(figsize=(1.1 * df.shape[1] + 3, 0.45 * df.shape[0] + 1.5))
    im = ax.imshow(df.values, cmap="Blues", vmin=0, vmax=max(60, np.nanmax(df.values)), aspect="auto")
    ax.set_xticks(range(df.shape[1]), df.columns)
    ax.set_yticks(range(df.shape[0]), df.index)
    vmax = im.get_clim()[1]
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 * vmax else INK)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.03, label=cbar_label)
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=200)
    plt.close(fig)


def nonmi_composition(db):
    big = db.groupby("device").filter(lambda s: len(s) >= MIN_GROUP_ECGS)
    non = big[big["mi"] == 0]
    classes = ["NORM", "STTC", "CD", "HYP"]
    # Percent of each device's non-MI ECGs carrying each class. ECGs can carry
    # several classes, so a row can add up to more than 100%.
    rows = {
        dev: {c: 100 * sub["superclasses"].apply(lambda s: c in s).mean() for c in classes}
        for dev, sub in non.groupby("device")
    }
    comp = pd.DataFrame(rows).T[classes].round(1)
    comp = comp.loc[big["device"].value_counts().index.intersection(comp.index)]
    comp.to_csv(TABLE_DIR / "b_nonmi_composition_by_device.csv")
    share_heatmap(
        comp,
        "[EDA] What the non-MI ECGs are, by device (% of non-MI ECGs; can exceed 100%)\n"
        "STTC changes can mimic MI, so more STTC means more likely false alarms",
        "b_nonmi_composition_by_device.png",
        "% of device's non-MI ECGs",
    )
    return comp


def mi_subtypes(db):
    mi = db[db["mi"] == 1]
    mi = mi.groupby("device").filter(lambda s: len(s) >= MIN_MI_CASES)
    exploded = mi[["device", "mi_subclasses"]].explode("mi_subclasses")
    ct = pd.crosstab(exploded["device"], exploded["mi_subclasses"])
    # Percent of the device's MI ECGs that carry each subtype.
    n_mi = mi.groupby("device").size()
    pct = (ct.div(n_mi, axis=0) * 100).round(1)
    pct = pct.loc[n_mi.sort_values(ascending=False).index]
    pct.to_csv(TABLE_DIR / "b_mi_subtypes_by_device.csv")
    share_heatmap(
        pct,
        "[EDA] Which MI subtypes each device recorded (% of the device's MI ECGs)",
        "b_mi_subtypes_by_device.png",
        "% of device's MI ECGs",
    )
    return pct


# ----------------------------------------------------------------------------
# G. Other checks written to a short text file
# ----------------------------------------------------------------------------
def other_checks(db, top_share):
    per_patient = db.groupby("patient_id").size()
    lines = [
        f"ECGs: {len(db)}   patients: {db['patient_id'].nunique()}",
        f"Patients with more than one ECG: {(per_patient > 1).sum()} "
        f"({100 * (per_patient > 1).mean():.1f}%); most ECGs for one patient: {per_patient.max()}",
        "Folds keep each patient in one fold, so the test fold has no training patients: "
        f"{db.groupby('patient_id')['strat_fold'].nunique().max() == 1}",
        f"ECGs with a pacemaker note: {db['pacemaker'].notna().sum() if 'pacemaker' in db else 'n/a'}",
        f"ECGs with extra beats noted: {db['extra_beats'].notna().sum() if 'extra_beats' in db else 'n/a'}",
        "",
        "Share of each device's ECGs from its main site (near 1.0 = device and site overlap):",
        top_share.sort_values(ascending=False).to_string(),
    ]
    (TABLE_DIR / "b_other_checks.txt").write_text("\n".join(lines))
    print("\n".join(lines))


# ----------------------------------------------------------------------------
# H. Main EDA figure: MI rate by group with 95% confidence intervals
# ----------------------------------------------------------------------------
def mi_rate_figure(db):
    panels = [
        ("device", "Recording device"),
        ("site_label", "Recording site"),
        ("age_group", "Age group"),
        ("sex", "Sex code (verify which is male)"),
        ("any_signal_issue", "Signal quality"),
    ]
    blocks = []
    for col, title in panels:
        g = db.groupby(col, observed=True)["mi"].agg(["sum", "size"]).reset_index()
        g = g[g["size"] >= MIN_GROUP_ECGS]
        if col == "device":
            g = g.sort_values("sum", ascending=True)
        g["rate"] = 100 * g["sum"] / g["size"]
        ci = g.apply(lambda r: wilson_ci(r["sum"], r["size"]), axis=1)
        g["lo"] = [100 * c[0] for c in ci]
        g["hi"] = [100 * c[1] for c in ci]
        g["label"] = g[col].astype(str) + "  (n=" + g["size"].astype(int).astype(str) + ")"
        blocks.append((title, g))

    heights = [len(g) + 0.8 for _, g in blocks]
    fig, axes = plt.subplots(
        len(blocks), 1, figsize=(8, 0.32 * sum(heights) + 1.5),
        sharex=True, gridspec_kw={"height_ratios": heights},
    )
    overall = 100 * db["mi"].mean()
    for ax, (title, g) in zip(axes, blocks):
        y = np.arange(len(g))
        ax.hlines(y, g["lo"], g["hi"], color=BLUE, linewidth=2)
        ax.plot(g["rate"], y, "o", color=BLUE, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(overall, color="#898781", linestyle="--", linewidth=1)
        ax.set_yticks(y, g["label"])
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.7, len(g) - 0.3)
    axes[-1].set_xlabel("% of ECGs labeled MI (dot) with 95% confidence interval (line)")
    axes[0].text(overall, len(blocks[0][1]) - 0.3, f" overall {overall:.0f}%", fontsize=8,
                 color="#898781", va="bottom")
    fig.suptitle("[EDA] How common MI is varies widely across devices and patient groups",
                 x=0.02, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "b_mi_rate_with_ci.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# I. Example ECGs for the poster
# ----------------------------------------------------------------------------
def example_ecgs(db, ptbxl_dir):
    try:
        import wfdb
    except ImportError:
        print("wfdb not installed; skipping example ECG figure")
        return
    test = db[db["strat_fold"] == TEST_FOLD]
    mi_ex = test[(test["mi"] == 1) & (test["mi_likelihood"] == 100)].iloc[0]
    norm_ex = test[test["superclasses"].apply(lambda s: s == ["NORM"])].iloc[0]
    leads_to_show = ["II", "V2", "V5"]

    fig, axes = plt.subplots(len(leads_to_show), 2, figsize=(11, 5), sharex=True, sharey="row")
    for col, (name, row) in enumerate([("Labeled MI", mi_ex), ("Normal", norm_ex)]):
        signal, meta = wfdb.rdsamp(str(ptbxl_dir / row["filename_lr"]))
        t = np.arange(signal.shape[0]) / meta["fs"]
        for r, lead in enumerate(leads_to_show):
            ax = axes[r, col]
            ax.plot(t, signal[:, meta["sig_name"].index(lead)], color=INK if col else BLUE, linewidth=1)
            ax.grid(color=GRID)
            if col == 0:
                ax.set_ylabel(f"Lead {lead}\n(mV)")
            if r == 0:
                ax.set_title(name, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("Seconds")
    fig.suptitle("[EDA] What the model sees: 10-second, 12-lead ECGs (3 leads shown)", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "b_example_ecgs.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptbxl_dir", type=Path, required=True)
    args = parser.parse_args()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    db = load(args.ptbxl_dir)

    top_share = device_by_site(db)
    t_dev = table1(db, "device")
    t_site = table1(db, "site_label")
    plot_label_quality(t_dev)
    tf = testfold_counts(db)
    nonmi_composition(db)
    mi_subtypes(db)
    mi_rate_figure(db)
    example_ecgs(db, args.ptbxl_dir)
    print()
    other_checks(db, top_share)

    pd.set_option("display.width", 200)
    print("\nTable 1 by device\n", t_dev.to_string(index=False))
    print("\nTable 1 by site\n", t_site.to_string(index=False))
    print("\nTest fold: groups with too few MI cases to test")
    print(tf.loc[~tf["enough_mi_to_test"], ["grouping", "group_value", "ecgs", "mi_cases"]].to_string(index=False))
    print(f"\nTables in {TABLE_DIR}, figures in {FIG_DIR}")


if __name__ == "__main__":
    main()

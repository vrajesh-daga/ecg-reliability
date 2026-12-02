"""
04_evaluate.py  -  Step 4 of the ECG reliability project (CPH 100)

What this does
--------------
Reads the predictions saved by 03_train.py and answers the project question:
does an MI alert, set on development data to catch 95% of MIs, stay reliable
on new patients from familiar sites and at a site the model never saw?

For each predictions file it produces:

  A. Main results at the 95% target          eval_<tag>_main.csv
     sensitivity, flag rate, PPV, false alarms per detected MI, AUROC,
     with 95% patient-level bootstrap confidence intervals
  B. Threshold sweep (80, 85, 90, 95, 99%)    eval_<tag>_sweep.csv, [Threshold] figure
  C. Subgroups: age, sex, device, signal      eval_<tag>_subgroups.csv, [Subgroup] figure
     quality, label quality
  D. Local threshold re-selection             eval_<tag>_recal.csv, [Recal] figure
     (held-out-site files only): how many labeled ECGs from the new site are
     needed to restore 95% sensitivity?
  E. Calibration: do predicted probabilities  eval_<tag>_calibration.csv
     match how common MI actually is, before and after a prevalence correction?

Reliability rule (fixed before looking at results):
  the alert is RELIABLE in a group if its sensitivity is at least 90%,
  i.e. within 5 points of the 95% target.

Run from the repo root
----------------------
  python scripts/04_evaluate.py                      # every preds_*.csv
  python scripts/04_evaluate.py --preds outputs/predictions/preds_resnet_holdout_site1_seed0.csv
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PRED_DIR = Path("outputs/predictions")
TABLE_DIR = Path("outputs/tables")
FIG_DIR = Path("outputs/figures")

MAIN_TARGET = 0.95
SWEEP_TARGETS = [0.80, 0.85, 0.90, 0.95, 0.99]
RELIABLE_FLOOR = 0.90
MIN_MI = 30
N_BOOT = 1000
CAL_SIZES = [50, 100, 200, 500, 1000]
CAL_REPEATS = 100

BLUE, ORANGE, GRAY, INK, GRID = "#2a78d6", "#eb6834", "#898781", "#3d3d3a", "#e1e0d9"
SPLIT_NAMES = {"test_familiar": "Familiar sites (new patients)", "test_unseen": "Unseen site"}


# ----------------------------------------------------------------------------
# Threshold and metrics
# ----------------------------------------------------------------------------
def threshold_for_sensitivity(probs, labels, target):
    """Highest cutoff that still flags at least `target` of the MI ECGs.

    Plain English: sort the MI ECGs' scores from lowest to highest. To catch
    95% of them, the cutoff must sit at the score of the MI ECG at the 5%
    mark; everything at or above it is flagged.
    """
    pos = np.sort(probs[labels == 1])
    k = int(np.floor((1 - target) * len(pos)))
    return pos[min(k, len(pos) - 1)]


def point_metrics(p, y, t):
    flag = p >= t
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    n_pos = int((y == 1).sum())
    return {
        "n_ecgs": len(y),
        "n_mi": n_pos,
        "mi_rate": y.mean(),
        # Sensitivity: share of real MIs the alert catches.
        "sensitivity": tp / n_pos if n_pos else np.nan,
        # Flag rate: share of ALL ECGs sent for review (clinician workload).
        "flag_rate": flag.mean(),
        # PPV: share of alerts that are real MIs.
        "ppv": tp / (tp + fp) if tp + fp else np.nan,
        # How many false alarms a clinician sees for each MI caught.
        "false_alarms_per_detected_mi": fp / tp if tp else np.nan,
        # AUROC: ranking quality across ALL thresholds (needs both classes).
        "auroc": roc_auc_score(y, p) if 0 < n_pos < len(y) else np.nan,
    }


def bootstrap_ci(p, y, patient, t, rng):
    """95% confidence intervals for sensitivity and flag rate.

    Plain English: we redraw the test PATIENTS with replacement 1,000 times
    (keeping each patient's ECGs together, since ECGs from one person are not
    independent), recompute the metric each time, and take the middle 95% of
    the results. A wide interval means the estimate is uncertain.
    """
    flag = p >= t
    codes, pid = np.unique(patient, return_inverse=True)
    n_p = len(codes)
    per = lambda w: np.bincount(pid, weights=w, minlength=n_p)
    tp, pos, fl, cnt = per((flag & (y == 1)).astype(float)), per(y.astype(float)), per(flag.astype(float)), per(np.ones(len(y)))
    draws = rng.integers(0, n_p, size=(N_BOOT, n_p))
    with np.errstate(invalid="ignore", divide="ignore"):
        sens = tp[draws].sum(1) / pos[draws].sum(1)
        fr = fl[draws].sum(1) / cnt[draws].sum(1)
    q = lambda a: np.nanpercentile(a, [2.5, 97.5])
    s_lo, s_hi = q(sens) if pos.sum() else (np.nan, np.nan)
    f_lo, f_hi = q(fr)
    return {"sens_lo": s_lo, "sens_hi": s_hi, "flag_lo": f_lo, "flag_hi": f_hi}


def evaluate_group(df, t, rng):
    p, y = df["prob"].values, df["mi"].values
    m = point_metrics(p, y, t)
    m.update(bootstrap_ci(p, y, df["patient_id"].values, t, rng))
    m["enough_mi"] = m["n_mi"] >= MIN_MI
    # Reliable only if we have enough MIs to judge AND sensitivity >= 90%.
    m["reliable"] = (m["sensitivity"] >= RELIABLE_FLOOR) if m["enough_mi"] else np.nan
    return m


# ----------------------------------------------------------------------------
# A + B. Main results and threshold sweep
# ----------------------------------------------------------------------------
def main_and_sweep(preds, tag, rng):
    val = preds[preds["split"] == "val"]
    tests = [s for s in ["test_familiar", "test_unseen"] if s in preds["split"].unique()]
    rows = []
    for target in SWEEP_TARGETS:
        t = threshold_for_sensitivity(val["prob"].values, val["mi"].values, target)
        for s in tests:
            m = evaluate_group(preds[preds["split"] == s], t, rng)
            rows.append({"target": target, "threshold": t, "split": s, **m})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(TABLE_DIR / f"eval_{tag}_sweep.csv", index=False)
    main = sweep[sweep["target"] == MAIN_TARGET]
    main.to_csv(TABLE_DIR / f"eval_{tag}_main.csv", index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for s, color, marker in [("test_familiar", BLUE, "o"), ("test_unseen", ORANGE, "s")]:
        d = sweep[sweep["split"] == s]
        if d.empty:
            continue
        x = 100 * d["target"]
        a1.plot(x, 100 * d["sensitivity"], color=color, marker=marker, linewidth=2, label=SPLIT_NAMES[s])
        a1.fill_between(x, 100 * d["sens_lo"], 100 * d["sens_hi"], color=color, alpha=0.12, linewidth=0)
        a2.plot(x, 100 * d["flag_rate"], color=color, marker=marker, linewidth=2, label=SPLIT_NAMES[s])
        a2.fill_between(x, 100 * d["flag_lo"], 100 * d["flag_hi"], color=color, alpha=0.12, linewidth=0)
    a1.plot([78, 100], [78, 100], color=GRAY, linestyle="--", linewidth=1, label="Achieved = promised")
    a1.set_xlabel("Promised sensitivity (set on development data, %)")
    a1.set_ylabel("Achieved sensitivity on test data (%)")
    a1.set_title("Does the alert catch as many MIs as promised?", loc="left", fontsize=10)
    a2.set_xlabel("Promised sensitivity (%)")
    a2.set_ylabel("ECGs flagged for review (%)")
    a2.set_title("How many ECGs does it flag?", loc="left", fontsize=10)
    for a in (a1, a2):
        a.grid(color=GRID)
        a.set_axisbelow(True)
    a1.legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(f"[Threshold] Promised vs achieved performance at fixed thresholds ({tag})", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"eval_{tag}_threshold_sweep.png", dpi=200)
    plt.close(fig)
    return main, threshold_for_sensitivity(val["prob"].values, val["mi"].values, MAIN_TARGET)


# ----------------------------------------------------------------------------
# C. Subgroups at the 95% threshold
# ----------------------------------------------------------------------------
def subgroups(preds, t, tag, rng):
    groupings = {
        "age_group": "Age group",
        "sex": "Sex code",
        "device": "Device",
        "signal_issue": "Signal issue noted (1 = yes)",
        "validated_by_human": "Label checked by a person (1 = yes)",
    }
    rows = []
    for s in [x for x in ["test_familiar", "test_unseen"] if x in preds["split"].unique()]:
        d = preds[preds["split"] == s]
        for col, nice in groupings.items():
            for g, sub in d.groupby(col, observed=True):
                if len(sub) < 20:
                    continue
                rows.append({"split": s, "grouping": nice, "group": str(g), **evaluate_group(sub, t, rng)})
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / f"eval_{tag}_subgroups.csv", index=False)

    # Figure: AUROC next to sensitivity, per subgroup, on the most relevant split.
    s = "test_unseen" if "test_unseen" in out["split"].values else "test_familiar"
    d = out[(out["split"] == s) & out["enough_mi"]].copy()
    if d.empty:
        return out
    d["label"] = d["grouping"].str.replace(r" \(.*\)", "", regex=True) + ": " + d["group"] + \
        "  (MI=" + d["n_mi"].astype(str) + ")"
    d = d.iloc[::-1]
    y = np.arange(len(d))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 0.32 * len(d) + 1.8), sharey=True)
    a1.plot(d["auroc"], y, "o", color=BLUE, markeredgecolor="white")
    a1.set_xlabel("AUROC (ranking, all thresholds)")
    a2.hlines(y, 100 * d["sens_lo"], 100 * d["sens_hi"], color=BLUE, linewidth=2)
    a2.plot(100 * d["sensitivity"], y, "o", color=BLUE, markeredgecolor="white")
    a2.axvline(100 * MAIN_TARGET, color=GRAY, linestyle="--", linewidth=1)
    a2.axvspan(0, 100 * RELIABLE_FLOOR, color="#d03b3b", alpha=0.06, linewidth=0)
    a2.set_xlim(max(0, 100 * d["sens_lo"].min() - 5), 100)
    a2.set_xlabel("Sensitivity at the 95% threshold (%)\nshaded = below 90% reliability floor")
    a3.hlines(y, 100 * d["flag_lo"], 100 * d["flag_hi"], color=BLUE, linewidth=2)
    a3.plot(100 * d["flag_rate"], y, "o", color=BLUE, markeredgecolor="white")
    a3.set_xlabel("ECGs flagged (%)")
    a1.set_yticks(y, d["label"])
    for a in (a1, a2, a3):
        a.grid(axis="x", color=GRID)
        a.set_axisbelow(True)
    fig.suptitle(f"[Subgroup] AUROC hides what happens at the alert threshold: {SPLIT_NAMES[s]} ({tag})",
                 x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"eval_{tag}_subgroups.png", dpi=200)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------
# D. Re-selecting the threshold with a few labeled ECGs from the new site
# ----------------------------------------------------------------------------
def local_recalibration(preds, t0, tag, rng):
    site = preds[preds["split"] == "test_unseen"]
    if site.empty:
        return None
    # Split the unseen site's PATIENTS in half once: one half is the pool we
    # may borrow labeled ECGs from, the other half is a fixed final test set.
    patients = site["patient_id"].unique()
    rng.shuffle(patients)
    pool_p = set(patients[: len(patients) // 2])
    pool = site[site["patient_id"].isin(pool_p)]
    test = site[~site["patient_id"].isin(pool_p)]
    p_test, y_test = test["prob"].values, test["mi"].values

    base = point_metrics(p_test, y_test, t0)
    rows = [{"method": "keep original threshold", "n_local": 0, "repeat": 0,
             "sensitivity": base["sensitivity"], "flag_rate": base["flag_rate"]}]
    for n in CAL_SIZES:
        if n > len(pool):
            continue
        for r in range(CAL_REPEATS):
            sample = pool.sample(n=n, random_state=int(rng.integers(1e9)))
            if sample["mi"].sum() < 5:
                continue  # too few MIs in this draw to set a threshold
            # Choose a new cutoff that catches 95% of the MIs in the small
            # local sample, then check it on the separate local test half.
            t_new = threshold_for_sensitivity(sample["prob"].values, sample["mi"].values, MAIN_TARGET)
            m = point_metrics(p_test, y_test, t_new)
            rows.append({"method": "re-select threshold locally", "n_local": n, "repeat": r,
                         "sensitivity": m["sensitivity"], "flag_rate": m["flag_rate"]})
    rec = pd.DataFrame(rows)
    rec.to_csv(TABLE_DIR / f"eval_{tag}_recal_raw.csv", index=False)

    loc = rec[rec["method"] == "re-select threshold locally"]
    summ = loc.groupby("n_local").agg(
        sens_mean=("sensitivity", "mean"),
        sens_p05=("sensitivity", lambda a: np.percentile(a, 5)),
        sens_p95=("sensitivity", lambda a: np.percentile(a, 95)),
        # Share of repeats in which the re-selected threshold met the 90% floor.
        pct_reliable=("sensitivity", lambda a: 100 * (a >= RELIABLE_FLOOR).mean()),
        flag_mean=("flag_rate", "mean"),
    ).reset_index()
    summ["original_threshold_sensitivity"] = base["sensitivity"]
    summ["original_threshold_flag_rate"] = base["flag_rate"]
    summ.to_csv(TABLE_DIR / f"eval_{tag}_recal.csv", index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(summ))
    a1.fill_between(x, 100 * summ["sens_p05"], 100 * summ["sens_p95"], color=ORANGE, alpha=0.15, linewidth=0)
    a1.plot(x, 100 * summ["sens_mean"], color=ORANGE, marker="s", linewidth=2, label="Re-selected on local sample")
    a1.axhline(100 * base["sensitivity"], color=BLUE, linewidth=2, linestyle="-.", label="Original threshold")
    a1.axhline(100 * MAIN_TARGET, color=GRAY, linestyle="--", linewidth=1)
    a1.axhline(100 * RELIABLE_FLOOR, color="#d03b3b", linestyle=":", linewidth=1)
    a1.text(x[-1], 100 * RELIABLE_FLOOR - 1.2, "90% floor", color="#d03b3b", fontsize=8, ha="right")
    a1.set_ylabel("Sensitivity on unseen-site test half (%)")
    a1.set_title("Mean and middle 90% of 100 random local samples", loc="left", fontsize=10)
    a2.plot(x, 100 * summ["flag_mean"], color=ORANGE, marker="s", linewidth=2)
    a2.axhline(100 * base["flag_rate"], color=BLUE, linewidth=2, linestyle="-.")
    a2.set_ylabel("ECGs flagged (%)")
    a2.set_title("Workload", loc="left", fontsize=10)
    for a in (a1, a2):
        a.set_xticks(x, summ["n_local"].astype(str))
        a.set_xlabel("Labeled ECGs used from the new site")
        a.grid(color=GRID)
        a.set_axisbelow(True)
    a1.legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(f"[Recal] How many local labeled ECGs does it take to restore 95% sensitivity? ({tag})",
                 x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"eval_{tag}_recal.png", dpi=200)
    plt.close(fig)
    return summ


# ----------------------------------------------------------------------------
# E. Calibration: predicted vs actual MI rate
# ----------------------------------------------------------------------------
def calibration(preds, tag):
    """Compare the average predicted MI probability with the actual MI rate.

    Plain English: if the model is well calibrated, a group where it predicts
    30% on average should have about 30% MI. When a new site has fewer MIs
    than the development data, probabilities run too high. The prevalence
    correction rescales the odds by (new MI rate odds / development MI rate
    odds). It fixes the probabilities but, because it shifts every score the
    same way, it does not by itself restore sensitivity at a fixed cutoff.
    """
    val = preds[preds["split"] == "val"]
    pi_dev = val["mi"].mean()
    rows = []
    for s in [x for x in ["test_familiar", "test_unseen"] if x in preds["split"].unique()]:
        d = preds[preds["split"] == s]
        pi_new = d["mi"].mean()
        p = d["prob"].clip(1e-6, 1 - 1e-6)
        odds = p / (1 - p) * (pi_new / (1 - pi_new)) / (pi_dev / (1 - pi_dev))
        p_adj = odds / (1 + odds)
        rows.append({"split": s, "actual_mi_rate": pi_new, "development_mi_rate": pi_dev,
                     "mean_predicted": p.mean(), "mean_predicted_after_prevalence_correction": p_adj.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / f"eval_{tag}_calibration.csv", index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="*", type=Path, help="prediction files (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    files = args.preds or sorted(PRED_DIR.glob("preds_*.csv"))
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")

    for f in files:
        rng = np.random.default_rng(args.seed)
        tag = f.stem.replace("preds_", "")
        preds = pd.read_csv(f)
        print(f"\n{'=' * 80}\n{tag}\n{'=' * 80}")
        main_tbl, t95 = main_and_sweep(preds, tag, rng)
        cols = ["split", "n_ecgs", "n_mi", "mi_rate", "auroc", "sensitivity", "sens_lo", "sens_hi",
                "flag_rate", "ppv", "false_alarms_per_detected_mi", "reliable"]
        print(f"Threshold for 95% sensitivity on validation data: {t95:.4f}")
        print(main_tbl[cols].to_string(index=False))

        sub = subgroups(preds, t95, tag, rng)
        flagged = sub[(sub["reliable"] == False)]
        print(f"\nSubgroups below the 90% sensitivity floor: {len(flagged)}")
        if len(flagged):
            print(flagged[["split", "grouping", "group", "n_mi", "sensitivity", "sens_lo", "sens_hi"]].to_string(index=False))

        rec = local_recalibration(preds, t95, tag, rng)
        if rec is not None:
            print("\nRe-selecting the threshold with labeled ECGs from the unseen site")
            print(rec.to_string(index=False))

        print("\nCalibration (mean predicted probability vs actual MI rate)")
        print(calibration(preds, tag).to_string(index=False))
    print(f"\nTables in {TABLE_DIR}, figures in {FIG_DIR}")


if __name__ == "__main__":
    main()

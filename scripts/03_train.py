"""
03_train.py  -  Step 3 of the ECG reliability project (CPH 100)

What this does
--------------
Trains one model and saves its predicted MI probability for every ECG it is
evaluated on. Threshold choice and all reliability metrics happen later in
04_evaluate.py, using these saved predictions, so training runs only once.

Two models
  --model resnet   1D ResNet on the raw 12-lead signals (main model)
  --model logreg   logistic regression on simple summary features (baseline)

Two experiments
  --heldout_site none   standard PTB-XL split: train folds 1-8, validate on
                        fold 9, test on fold 10 (all sites mixed)
  --heldout_site 1      site 1 is removed completely. Train on folds 1-8 of the
                        other sites, validate on their fold 9, test on their
                        fold 10 ("familiar sites") AND on all of site 1
                        ("unseen site").

Run from the repo root (after 02_prepare_signals.py)
-----------------------------------------------------
  python scripts/03_train.py --model logreg --heldout_site none
  python scripts/03_train.py --model resnet --heldout_site none
  python scripts/03_train.py --model resnet --heldout_site 1

Outputs
  outputs/predictions/preds_<model>_<experiment>_seed<seed>.csv
  outputs/models/<model>_<experiment>_seed<seed>.pt      (resnet only, not committed)
  outputs/figures/train_curve_<model>_<experiment>_seed<seed>.png
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA_DIR = Path("data/processed")
PRED_DIR = Path("outputs/predictions")
MODEL_DIR = Path("outputs/models")
FIG_DIR = Path("outputs/figures")

TRAIN_FOLDS = list(range(1, 9))
VAL_FOLD = 9
TEST_FOLD = 10


# ----------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------
def make_splits(meta: pd.DataFrame, heldout_site: str) -> pd.Series:
    """Return a 'split' label for every ECG: train / val / test_familiar /
    test_unseen / unused.

    Every split is by PATIENT: PTB-XL's folds already keep all of a patient's
    ECGs in one fold, so no patient is in both training and testing.
    """
    split = pd.Series("unused", index=meta.index)
    fold = meta["strat_fold"]

    if heldout_site == "none":
        split[fold.isin(TRAIN_FOLDS)] = "train"
        split[fold == VAL_FOLD] = "val"
        split[fold == TEST_FOLD] = "test_familiar"
        return split

    s = int(heldout_site)
    in_site = meta["site"] == s
    # Patients who ever appeared at the held-out site are kept out of
    # training entirely, so the unseen-site test contains no familiar people.
    site_patients = set(meta.loc[in_site, "patient_id"])
    seen_elsewhere = meta["patient_id"].isin(site_patients) & ~in_site

    other = ~in_site & ~seen_elsewhere
    split[other & fold.isin(TRAIN_FOLDS)] = "train"
    split[other & (fold == VAL_FOLD)] = "val"
    split[other & (fold == TEST_FOLD)] = "test_familiar"
    split[in_site] = "test_unseen"
    return split


# ----------------------------------------------------------------------------
# Baseline: logistic regression on summary features
# ----------------------------------------------------------------------------
def run_logreg(meta, split, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feats = pd.read_csv(DATA_DIR / "features.csv").set_index("ecg_id").loc[meta["ecg_id"]]
    X = feats.values
    y = meta["mi"].values
    tr = (split == "train").values

    # StandardScaler puts every feature on the same scale, using the TRAINING
    # data only, so no information from validation/test leaks in.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed))
    model.fit(X[tr], y[tr])
    return model.predict_proba(X)[:, 1], None


# ----------------------------------------------------------------------------
# Main model: 1D ResNet
# ----------------------------------------------------------------------------
def build_resnet():
    import torch.nn as nn

    class Block(nn.Module):
        """Two convolutions plus a 'skip connection' that adds the input back.

        The skip lets the training signal flow straight through, which is
        what makes deeper networks trainable.
        """

        def __init__(self, c_in, c_out, stride):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv1d(c_in, c_out, 7, stride=stride, padding=3, bias=False),
                nn.BatchNorm1d(c_out), nn.ReLU(inplace=True),
                nn.Conv1d(c_out, c_out, 7, padding=3, bias=False),
                nn.BatchNorm1d(c_out),
            )
            self.skip = (nn.Identity() if stride == 1 and c_in == c_out else
                         nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                                       nn.BatchNorm1d(c_out)))
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.act(self.body(x) + self.skip(x))

    class ResNet1d(nn.Module):
        def __init__(self):
            super().__init__()
            # Each convolution is a small filter sliding along time, firing
            # when it sees a particular wave shape (e.g. a Q wave or a raised
            # ST segment). Deeper blocks combine shapes across beats and leads.
            self.stem = nn.Sequential(
                nn.Conv1d(12, 64, 15, stride=2, padding=7, bias=False),
                nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(3, 2, 1),
            )
            self.blocks = nn.Sequential(
                Block(64, 64, 1), Block(64, 64, 1),
                Block(64, 128, 2), Block(128, 128, 1),
                Block(128, 256, 2), Block(256, 256, 1),
            )
            # Average over time, so the model's answer doesn't depend on
            # where in the 10 seconds the pattern appeared.
            self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 1))

        def forward(self, x):          # x: (batch, 12 leads, 1000 samples)
            return self.head(self.blocks(self.stem(x))).squeeze(1)  # one score per ECG

    return ResNet1d()


def pick_device(requested):
    import torch

    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_resnet(meta, split, seed, epochs, batch_size, lr, device_name, tag):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = pick_device(device_name)
    print(f"Training on: {device}")

    X = np.load(DATA_DIR / "X_100hz.npy", mmap_mode="r")
    y = meta["mi"].values.astype(np.float32)
    idx = {k: np.where(split.values == k)[0] for k in ["train", "val"]}

    # Normalise each lead using the TRAINING ECGs only (mean 0, spread 1).
    # Using validation or test data here would leak information.
    x_tr = np.asarray(X[idx["train"]])
    mu = x_tr.mean(axis=(0, 1), keepdims=True)
    sd = x_tr.std(axis=(0, 1), keepdims=True) + 1e-6

    def to_tensor(rows):
        x = (np.asarray(X[rows]) - mu) / sd
        return torch.from_numpy(x.transpose(0, 2, 1).astype(np.float32))  # -> (n, 12, 1000)

    train_ds = TensorDataset(to_tensor(idx["train"]), torch.from_numpy(y[idx["train"]]))
    del x_tr
    val_x = to_tensor(idx["val"])
    val_y = y[idx["val"]]
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    model = build_resnet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader))
    # Binary cross-entropy: penalises confident wrong answers most. No class
    # weighting: the 95%-sensitivity threshold set later handles the fact
    # that only ~25% of ECGs are MI.
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def predict(x_cpu):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(x_cpu), 512):
                out.append(torch.sigmoid(model(x_cpu[i:i + 512].to(device))).cpu().numpy())
        return np.concatenate(out)

    history, best_auc, best_state, patience = [], -1, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(xb)
        val_auc = roc_auc_score(val_y, predict(val_x))
        history.append({"epoch": epoch, "train_loss": total / len(train_ds), "val_auroc": val_auc})
        print(f"  epoch {epoch:2d}  train loss {total / len(train_ds):.4f}  val AUROC {val_auc:.4f}  "
              f"({time.time() - t0:.0f}s)")
        # Keep the epoch with the best validation AUROC; stop if it hasn't
        # improved for 5 epochs (early stopping limits overfitting).
        if val_auc > best_auc:
            best_auc, patience = val_auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 5:
                print("  early stopping")
                break

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "mu": mu, "sd": sd}, MODEL_DIR / f"resnet_{tag}.pt")

    # Score every ECG that is evaluated (val + both test sets), in chunks.
    probs = np.full(len(meta), np.nan)
    eval_rows = np.where(split.isin(["val", "test_familiar", "test_unseen"]).values)[0]
    for i in range(0, len(eval_rows), 2000):
        rows = eval_rows[i:i + 2000]
        probs[rows] = predict(to_tensor(rows))
    return probs, pd.DataFrame(history)


def plot_history(hist, tag):
    # Two panels rather than one chart with two y-axes, which is hard to read.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2))
    ax1.plot(hist["epoch"], hist["train_loss"], color="#2a78d6", linewidth=2)
    ax1.set_title("Training loss (lower is better)", loc="left", fontsize=10)
    ax2.plot(hist["epoch"], hist["val_auroc"], color="#2a78d6", linewidth=2, marker="o", markersize=4)
    ax2.set_title("Validation AUROC (higher is better)", loc="left", fontsize=10)
    for ax in (ax1, ax2):
        ax.set_xlabel("Epoch")
        ax.grid(color="#e1e0d9")
    fig.suptitle(f"[ResNet] Training progress ({tag})", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"train_curve_resnet_{tag}.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["resnet", "logreg"], required=True)
    p.add_argument("--heldout_site", default="none", help="'none' or a site number, e.g. 1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    args = p.parse_args()
    for d in [PRED_DIR, MODEL_DIR, FIG_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA_DIR / "meta.csv")
    split = make_splits(meta, args.heldout_site)
    exp = "random" if args.heldout_site == "none" else f"holdout_site{args.heldout_site}"
    tag = f"{exp}_seed{args.seed}"

    counts = pd.crosstab(split, meta["mi"]).rename(columns={0: "non_MI", 1: "MI"})
    print(f"Experiment: {exp}\n{counts}\n")

    if args.model == "logreg":
        probs, hist = run_logreg(meta, split, args.seed)
    else:
        probs, hist = run_resnet(meta, split, args.seed, args.epochs, args.batch_size, args.lr, args.device, tag)
        plot_history(hist, tag)
        hist.to_csv(PRED_DIR / f"history_resnet_{tag}.csv", index=False)

    out = meta.drop(columns=["filename_lr"]).copy()
    out["split"] = split.values
    out["prob"] = probs
    out = out[out["split"].isin(["val", "test_familiar", "test_unseen"])]
    path = PRED_DIR / f"preds_{args.model}_{tag}.csv"
    out.to_csv(path, index=False)

    # Quick check only. AUROC = chance that a random MI ECG scores higher than
    # a random non-MI ECG (0.5 = coin flip, 1.0 = perfect ranking).
    print("\nAUROC (quick check; full reliability analysis is in 04_evaluate.py)")
    for s, g in out.groupby("split"):
        print(f"  {s:14s} n={len(g):5d}  MI={int(g['mi'].sum()):4d}  AUROC={roc_auc_score(g['mi'], g['prob']):.3f}")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()

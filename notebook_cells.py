"""
PawSense — Kaggle Notebook Enhancement Cells (Drop-in Python Code)
==================================================================
Paste these cells into your existing LightGBM + StratifiedGroupKFold(RescuerID)
notebook *after* computing `oof_lgb`, `y`, and `train_df`.

Required variables from existing notebook:
  - y: np.ndarray of binary target (AdoptionSpeed == 4, 14,993 rows, positive rate ~0.2799)
  - oof_lgb: np.ndarray of out-of-fold probabilities from 5-fold LightGBM (StratifiedGroupKFold by RescuerID)
  - train_df: pd.DataFrame containing 'Type' (1=Dog, 2=Cat), 'RescuerID', and the 8 What-if features
  - feature_cols: list[str] of LightGBM feature names
  - models: list[lgb.Booster or LGBMClassifier] of trained fold models
Optional variables:
  - oof_lr: np.ndarray of out-of-fold LR probabilities (computed cleanly below if omitted)
  - fold_indices: list of (tr_idx, va_idx) tuples from your main LightGBM CV split.
                  Pass this so LR uses the exact same folds as LightGBM.
"""

# ==============================================================================
# CELL (a): Baseline Comparison Table (Constant vs. LR vs. LightGBM)
# Insert location: Immediately after 5-fold OOF evaluation finishes.
# Expected output: Clean DataFrame showing ROC-AUC, PR-AUC, and Brier Score.
#   - Constant baseline: ROC-AUC = 0.5000, PR-AUC ≈ 0.2799, Brier ≈ 0.2016
#   - LightGBM OOF:      ROC-AUC = 0.7747, PR-AUC = 0.5633, Brier = 0.1634
#   - LR What-if:        computed directly from CV below (reference exported LR AUC = 0.6211;
#                        validation detail in notebook)
# ==============================================================================
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

pos_rate = float(np.mean(y))
oof_const = np.full_like(y, fill_value=pos_rate, dtype=float)

# Compute 5-fold OOF LR if not already provided.
# Uses fold-internal training median imputation (no train/val leakage) and reuses
# the main LightGBM `fold_indices` if present.
if "oof_lr" not in globals():
    wi_features = ["Age", "PhotoAmt", "VideoAmt", "desc_len", "has_name", "medical_score", "is_free", "sent_score"]
    X_raw = train_df[wi_features].copy()

    if "fold_indices" in globals() and fold_indices is not None:
        splits = list(fold_indices)
        cv_note = "shared LightGBM folds"
    else:
        # Fallback: note this may differ slightly from main LightGBM folds if main model used different seed/shuffle.
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(sgkf.split(X_raw, y, groups=train_df["RescuerID"]))
        cv_note = "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)"

    oof_lr = np.zeros(len(y), dtype=float)
    for tr_idx, va_idx in splits:
        # Impute missing values using ONLY the training fold's medians
        tr_df = X_raw.iloc[tr_idx]
        va_df = X_raw.iloc[va_idx]
        tr_medians = tr_df.median()
        X_tr = tr_df.fillna(tr_medians).values
        X_va = va_df.fillna(tr_medians).values

        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        pipe.fit(X_tr, y[tr_idx])
        oof_lr[va_idx] = pipe.predict_proba(X_va)[:, 1]
    print(f"Computed LR 5-fold OOF ({cv_note}) with fold-internal median imputation.")

def eval_row(name, probs):
    return {
        "Model": name,
        "ROC-AUC": round(roc_auc_score(y, probs), 4),
        "PR-AUC": round(average_precision_score(y, probs), 4),
        "Brier": round(brier_score_loss(y, probs), 4),
    }

baseline_df = pd.DataFrame([
    eval_row(f"Constant baseline (p={pos_rate:.4f})", oof_const),
    eval_row("Logistic Regression (8 features, What-if)", oof_lr),
    eval_row("LightGBM (5-fold StratifiedGroupKFold)", oof_lgb),
])
print("=== Baseline Comparison Table (OOF) ===")
print(baseline_df.to_string(index=False))


# ==============================================================================
# CELL (b): Calibration Curve + Risk-Decile Actual Positive Rate Table
# Insert location: Directly after Cell (a).
# Expected output:
#   1. A matplotlib calibration plot (predicted probability vs. observed rate)
#   2. A 10-row risk-decile table showing lift from D1 (lowest) to D10 (highest)
# ==============================================================================
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

prob_true, prob_pred = calibration_curve(y, oof_lgb, n_bins=10, strategy="quantile")

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
ax.plot(prob_pred, prob_true, marker="o", color="#d95a3d", linewidth=2, label="LightGBM OOF")
ax.set_xlabel("Mean predicted risk (AdoptionSpeed = 4)")
ax.set_ylabel("Observed slow-adoption rate")
ax.set_title("PawSense Calibration Curve (5-fold StratifiedGroupKFold)")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("calibration_curve.png", dpi=150)
plt.show()

decile_df = pd.DataFrame({"y": y, "pred": oof_lgb})
decile_df["decile"] = pd.qcut(decile_df["pred"], q=10, labels=[f"D{i}" for i in range(1, 11)])
summary_decile = (
    decile_df.groupby("decile", observed=False)
    .agg(
        count=("y", "size"),
        mean_pred=("pred", "mean"),
        actual_pos_rate=("y", "mean"),
        slow_adoptions=("y", "sum"),
    )
    .reset_index()
)
summary_decile["mean_pred"] = summary_decile["mean_pred"].round(4)
summary_decile["actual_pos_rate"] = summary_decile["actual_pos_rate"].round(4)
print("\n=== Risk-Decile Actual Positive Rate Table ===")
print(summary_decile.to_string(index=False))


# ==============================================================================
# CELL (c): Dog vs. Cat Subset ROC-AUC, PR-AUC, and Brier Score (Computed Live)
# Insert location: Directly after Cell (b).
# Expected output: Separate verified metrics for Dogs (Type==1) and Cats (Type==2).
#   (Do NOT copy old numbers — read directly from the printed output below.)
# ==============================================================================
subset_rows = []
for type_code, label in [(1, "Dog"), (2, "Cat")]:
    mask = (train_df["Type"].values == type_code)
    yt, pt = y[mask], oof_lgb[mask]
    subset_rows.append({
        "Species": label,
        "Count": int(mask.sum()),
        "Pos Rate": round(float(yt.mean()), 4),
        "ROC-AUC": round(roc_auc_score(yt, pt), 4),
        "PR-AUC": round(average_precision_score(yt, pt), 4),
        "Brier": round(brier_score_loss(yt, pt), 4),
    })

subset_df = pd.DataFrame(subset_rows)
print("\n=== Species Subset Evaluation (LightGBM OOF) ===")
print(subset_df.to_string(index=False))


# ==============================================================================
# CELL (d): LightGBM Feature Importance Plot (Mean Gain Across 5 Folds)
# Insert location: Directly after Cell (c).
# Expected output: Horizontal bar chart saved to feature_importance.png + top-20 table.
# ==============================================================================
imp_matrix = []
for m in models:
    # Works for both lightgbm.Booster and lightgbm.LGBMClassifier
    if hasattr(m, "booster_"):
        imp = m.booster_.feature_importance(importance_type="gain")
    else:
        imp = m.feature_importance(importance_type="gain")
    imp_matrix.append(imp)

mean_gain = np.mean(imp_matrix, axis=0)
imp_df = (
    pd.DataFrame({"feature": feature_cols, "mean_gain": mean_gain})
    .sort_values("mean_gain", ascending=False)
    .reset_index(drop=True)
)
top20 = imp_df.head(20)
print("\n=== Top 20 Features by Mean Gain ===")
print(top20.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top20["feature"][::-1], top20["mean_gain"][::-1], color="#4682c4")
ax.set_xlabel("Mean Split Gain (5 folds)")
ax.set_title("PawSense LightGBM Top 20 Feature Importances")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()


# ==============================================================================
# CELL (e): Honest Stage-by-Stage Profiling Helper
# Insert location: Put at the top of your notebook, then wrap each major stage
#                  with `with time_stage("stage name"):` to measure real runtime.
#                  Finish by calling `print_timing_summary()` at the end.
# ==============================================================================
import time
from contextlib import contextmanager

STAGE_TIMINGS = []

@contextmanager
def time_stage(name: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        STAGE_TIMINGS.append({"stage": name, "seconds": round(elapsed, 2)})
        print(f"[TIMER] {name}: {elapsed:.2f}s ({elapsed / 60:.2f} min)")

def print_timing_summary():
    if not STAGE_TIMINGS:
        print("No stages recorded yet. Wrap code blocks with `with time_stage('...'):`.")
        return
    df_t = pd.DataFrame(STAGE_TIMINGS)
    total = df_t["seconds"].sum()
    df_t["pct_total"] = (df_t["seconds"] / max(total, 1e-9) * 100).round(1)
    df_t = df_t.sort_values("seconds", ascending=False).reset_index(drop=True)
    print("\n=== Stage Timing Summary ===")
    print(df_t.to_string(index=False))
    print(f"Total measured runtime: {total:.2f}s ({total / 60:.2f} min)")

# Example usage (uncomment in your notebook cells):
# with time_stage("Load CSV & metadata"):
#     train_df = pd.read_csv("/kaggle/input/petfinder-adoption-prediction/train/train.csv")
#
# with time_stage("Feature engineering"):
#     ...
#
# with time_stage("LightGBM 5-fold CV"):
#     ...
#
# with time_stage("LR What-if fit & JSON export"):
#     ...
#
# print_timing_summary()
#
# For quick single-line micro-benchmarks inside a Jupyter cell, use:
# %timeit -n 3 -r 3 your_function(sample_input)

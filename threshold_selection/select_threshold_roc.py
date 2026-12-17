#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Select the best threshold from test predictions using F1 score only.
Input:
    test_predictions.csv with columns:
        y_true
        y_score
Outputs:
    best_threshold_f1.json
    threshold_f1_results.csv
    roc_curve_f1_threshold.png
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

############## Paths
model_dir = "/path/to/model_rf/"
workdir = "/path/to/threshold_selection/"

os.makedirs(workdir, exist_ok=True)

input_csv = os.path.join(model_dir, "test_predictions.csv") # Input

out_threshold_csv = os.path.join(workdir, "threshold_f1_results.csv") # Outputs
out_threshold_json = os.path.join(workdir, "best_threshold_f1.json")
out_roc_png = os.path.join(workdir, "roc_curve_f1_threshold.png")
out_roc_points = os.path.join(workdir, "roc_curve_points.csv")

########### Settings
thresholds = np.arange(0.00, 1.001, 0.001)

df = pd.read_csv(input_csv)

required_cols = {"y_true", "y_score"}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in {input_csv}: {missing}")

y_true = df["y_true"].astype(int).values
y_score = df["y_score"].astype(float).values


############  Evaluate thresholds using F1
rows = []

for thr in thresholds:
    y_pred = (y_score >= thr).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    fpr_thr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    tpr_thr = recall

    rows.append({
        "threshold": thr,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy,
        "fpr": fpr_thr,
        "tpr": tpr_thr,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    })

threshold_df = pd.DataFrame(rows)

# Best threshold by maximum F1
best_idx = threshold_df["f1"].idxmax()
best = threshold_df.loc[best_idx].copy()

best_threshold = float(best["threshold"])
best_f1 = float(best["f1"])

threshold_df.to_csv(out_threshold_csv, index=False)

best_summary = {
    "criterion": "maximum F1 score",
    "best_threshold": best_threshold,
    "f1": float(best["f1"]),
    "precision": float(best["precision"]),
    "recall": float(best["recall"]),
    "specificity": float(best["specificity"]),
    "accuracy": float(best["accuracy"]),
    "fpr": float(best["fpr"]),
    "tpr": float(best["tpr"]),
    "tp": int(best["tp"]),
    "tn": int(best["tn"]),
    "fp": int(best["fp"]),
    "fn": int(best["fn"]),
    "n_test_samples": int(len(df)),
}

with open(out_threshold_json, "w") as f:
    json.dump(best_summary, f, indent=2)


############  ROC curve + AUC
fpr, tpr, roc_thresholds = roc_curve(y_true, y_score)
auc_value = roc_auc_score(y_true, y_score)

# Point on ROC curve closest to the best F1 threshold
roc_idx = np.argmin(np.abs(roc_thresholds - best_threshold))
best_fpr = fpr[roc_idx]
best_tpr = tpr[roc_idx]

########### Plot
plt.figure(figsize=(6.0, 5.5))

auc_color = "#2a9d8f"   
point_color = "#e76f51"

# Area under ROC curve
plt.fill_between(
    fpr,
    tpr,
    0,
    color=auc_color,
    alpha=0.15,
    label=f"AUC area = {auc_value:.3f}"
)

# ROC curve
plt.plot(
    fpr,
    tpr,
    color=auc_color,
    linewidth=3,
    label="ROC curve"
)

# Random classifier line
plt.plot(
    [0, 1],
    [0, 1],
    color="navy",
    linestyle="--",
    linewidth=2,
    alpha=0.85,
    label="Random classifier"
)

# Best F1 threshold point
plt.scatter(
    best_fpr,
    best_tpr,
    s=180,
    color=point_color,
    edgecolor="none",
    zorder=6,
    label=f"Best F1 threshold = {best_threshold:.3f}"
)

plt.annotate(
    f"F1 = {best_f1:.3f}\nThreshold = {best_threshold:.3f}",
    xy=(best_fpr, best_tpr),
    xytext=(20, -30),
    textcoords="offset points",
    fontsize=10.5,
    bbox=dict(
        boxstyle="round,pad=0.35",
        fc="white",
        ec="0.55",
        alpha=0.95
    )
)

# Styling
plt.xlabel("False Positive Rate (FPR)", fontsize=12, fontweight="bold")
plt.ylabel("True Positive Rate (TPR)", fontsize=12, fontweight="bold")
plt.title("ROC curve and F1-optimized threshold", fontsize=14, weight="bold")

plt.xlim(0, 1)
plt.ylim(0, 1)
plt.grid(True, linestyle=":", linewidth=0.8, alpha=0.55)

plt.legend(
    loc="lower right",
    frameon=True,
    framealpha=0.95,
    edgecolor="0.8",
    fontsize=10,
    markerscale=0.8 ###################################3
)

ax = plt.gca()

# Ejes (spines)
for spine in ax.spines.values():
    spine.set_color("#202020")      
    spine.set_linewidth(1.8)

# Ticks (números y marcas)
ax.tick_params(
    axis="both",
    which="major",
    labelsize=12,       
    width=1.6,
    length=6,
    colors="#202020"    
)


plt.tight_layout()
plt.savefig(out_roc_png, dpi=400, bbox_inches="tight")
plt.close()

############  Console summary
print("Best threshold selected using F1 score")
print(f"Input: {input_csv}")
print(f"AUC: {auc_value:.6f}")
print(f"Best threshold: {best_threshold:.6f}")
print(f"F1: {best['f1']:.6f}")
print(f"Precision: {best['precision']:.6f}")
print(f"Recall / TPR: {best['recall']:.6f}")
print(f"Specificity: {best['specificity']:.6f}")
print(f"Accuracy: {best['accuracy']:.6f}")
print(f"TP: {int(best['tp'])}")
print(f"TN: {int(best['tn'])}")
print(f"FP: {int(best['fp'])}")
print(f"FN: {int(best['fn'])}")
print()
print(f"Saved threshold table: {out_threshold_csv}")
print(f"Saved best threshold JSON: {out_threshold_json}")
print(f"Saved ROC figure: {out_roc_png}")

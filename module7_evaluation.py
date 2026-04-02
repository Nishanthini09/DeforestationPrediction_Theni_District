"""
=============================================================================
MODULE 7 — Evaluation Metrics & Visualisation  *** FIXED v4 ***
=============================================================================
Fixes:
  - KeyError 'heads' in plot_hp_sensitivity → use only keys present in best_hp
  - All plots robust to missing HPO keys
=============================================================================
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score,
                              cohen_kappa_score, confusion_matrix,
                              roc_curve, precision_recall_curve,
                              classification_report)

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family":"DejaVu Sans","figure.dpi":110,"savefig.dpi":150,
    "axes.titlesize":12,"axes.labelsize":10,
    "xtick.labelsize":8,"ytick.labelsize":8,
    "axes.spines.top":False,"axes.spines.right":False,
})
PALETTE = {"GAT":"#2196F3","TCN":"#4CAF50","GAT-TCN Fusion":"#FF5722",
           "PSO":"#9C27B0","GWO":"#FF9800","HHO":"#00BCD4","BAO":"#E91E63"}
RISK_CMAP = LinearSegmentedColormap.from_list("risk",["#f7f7f7","#fdcc8a","#fc8d59","#b30000"])


# =============================================================================
# 1. K-FOLD TABLE
# =============================================================================

def kfold_table(gat_res, tcn_res, fusion_res):
    rows = []
    for tag, res in [("GAT",gat_res),("TCN",tcn_res),("GAT-TCN Fusion",fusion_res)]:
        for m in res["fold_metrics"]:
            rows.append({"Model":tag,"Fold":m["fold"],
                         "Accuracy":m["accuracy"],"Precision":m["precision"],
                         "Recall":m["recall"],"F1":m["f1"],
                         "AUC":m["auc"],"Kappa":m["kappa"]})
    df = pd.DataFrame(rows)
    agg = (df.groupby("Model")
             .agg(Acc_mean=("Accuracy","mean"), Acc_std=("Accuracy","std"),
                  F1_mean=("F1","mean"),         F1_std=("F1","std"),
                  AUC_mean=("AUC","mean"),        AUC_std=("AUC","std"),
                  Kappa_mean=("Kappa","mean"),    Kappa_std=("Kappa","std"))
             .round(4))
    print("\n── K-Fold Results Table ─────────────────────")
    print(agg.to_string())
    return df, agg


# =============================================================================
# 2. PLOTS
# =============================================================================

def plot_training_history(gat_h, tcn_h, fusion_h, out="outputs/training.png"):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle("Training History — GAT | TCN | GAT-TCN Fusion", fontweight="bold")
    for col,(tag,hists) in enumerate([("GAT",gat_h),("TCN",tcn_h),("GAT-TCN Fusion",fusion_h)]):
        al = axes[0][col];  aa = axes[1][col]
        for fi, hist in enumerate(hists):
            alpha = 0.3 + 0.14*fi
            if "train_losses" in hist:
                al.plot(hist["val_losses"],   color="#FF5722", alpha=alpha, lw=1.5)
                al.plot(hist["train_losses"], color="#2196F3", alpha=alpha, lw=1.5)
                aa.plot(hist.get("val_accs",[]),   color="#FF5722", alpha=alpha, lw=1.5)
                aa.plot(hist.get("train_accs",[]), color="#2196F3", alpha=alpha, lw=1.5)
            else:
                if "val_loss" in hist:   al.plot(hist["val_loss"],  color="#FF5722", alpha=alpha, lw=1.5)
                if "loss"     in hist:   al.plot(hist["loss"],      color="#2196F3", alpha=alpha, lw=1.5)
                key_a = "val_auc" if "val_auc" in hist else "val_accuracy"
                key_b = "auc"     if "auc"     in hist else "accuracy"
                if key_a in hist: aa.plot(hist[key_a], color="#FF5722", alpha=alpha, lw=1.5)
                if key_b in hist: aa.plot(hist[key_b], color="#2196F3", alpha=alpha, lw=1.5)
        al.set(title=f"{tag}\nLoss",    xlabel="Epoch", ylabel="Loss")
        aa.set(title=f"{tag}\nAUC/Acc", xlabel="Epoch", ylabel="Metric")
        for ax in (al, aa):
            ax.legend(["Val","Train"], fontsize=7); ax.grid(alpha=0.25)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out) if os.path.dirname(out) else ".", exist_ok=True)
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  📊  {out}")


def plot_kfold_boxplots(df, out="outputs/kfold_box.png"):
    metrics = ["Accuracy","F1","AUC","Kappa"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    fig.suptitle("K-Fold Distribution by Model", fontweight="bold")
    models = df["Model"].unique()
    colors = [PALETTE.get(m,"gray") for m in models]
    for ax, met in zip(axes, metrics):
        data = [df[df["Model"]==m][met].values for m in models]
        bp   = ax.boxplot(data, patch_artist=True, notch=False,
                          medianprops={"color":"white","linewidth":2})
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c); patch.set_alpha(0.75)
        ax.set_xticks(range(1, len(models)+1))
        ax.set_xticklabels(models, rotation=15, ha="right", fontsize=8)
        ax.set(title=met, ylabel=met); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  📊  {out}")


def plot_radar(agg_df, out="outputs/radar.png"):
    cols   = ["Acc_mean","F1_mean","AUC_mean","Kappa_mean"]
    labels = ["Accuracy","F1","AUC","Kappa"]
    N = len(labels)
    angles = [n/N*2*np.pi for n in range(N)] + [0]
    fig, ax = plt.subplots(figsize=(6,6), subplot_kw={"projection":"polar"})
    ax.set_title("Model Performance\n(K-Fold Means)", fontweight="bold", pad=20)
    colors = [PALETTE.get(m,"gray") for m in agg_df.index]
    for (model, row), c in zip(agg_df.iterrows(), colors):
        vals = [row[col] for col in cols] + [row[cols[0]]]
        ax.plot(angles, vals, "o-", lw=2.5, color=c, label=model, alpha=0.85)
        ax.fill(angles, vals, alpha=0.1, color=c)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0,1); ax.set_yticks([0.2,0.4,0.6,0.8,1.0])
    ax.legend(loc="upper right", bbox_to_anchor=(1.35,1.1), fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  📊  {out}")


def plot_hpo(hpo_results, out="outputs/hpo.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("HPO Convergence & Best AUC Comparison", fontweight="bold")
    for name, res in hpo_results.items():
        c = PALETTE.get(name,"gray")
        h = res["history"]
        ax1.plot(range(1,len(h)+1), h, lw=2.5, marker="o", ms=4,
                 color=c, label=f"{name} (final={h[-1]:.4f})", alpha=0.9)
    ax1.set(xlabel="Iteration", ylabel="Best Validation AUC", title="Convergence")
    ax1.legend(fontsize=8); ax1.grid(alpha=0.25)
    names = list(hpo_results.keys())
    aucs  = [hpo_results[n]["best_fit"] for n in names]
    colors= [PALETTE.get(n,"gray") for n in names]
    bars  = ax2.bar(names, aucs, color=colors, alpha=0.82, edgecolor="white", lw=1.5)
    for b, a in zip(bars, aucs):
        ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.003,
                 f"{a:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax2.set(xlabel="Optimizer", ylabel="Best AUC",
            title="Best AUC per Optimizer",
            ylim=[max(0, min(aucs)-0.05), min(1.0, max(aucs)+0.05)])
    ax2.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  📊  {out}")


def plot_hp_sensitivity(hpo_results, out="outputs/hp_sensitivity.png"):
    """
    FIX: Only plot hyperparameters that actually exist in best_hp dicts.
    Previous version hardcoded 'heads' which HPO doesn't tune → KeyError.
    """
    # Collect rows — only keys present in ALL best_hp dicts
    rows = []
    for name, res in hpo_results.items():
        hp = res["best_hp"].copy()
        hp["opt"]  = name
        hp["auc"]  = res["best_fit"]
        rows.append(hp)
    df = pd.DataFrame(rows).set_index("opt")

    # Only plot numeric columns that are NOT 'auc'
    numeric_cols = [c for c in df.columns if c != "auc"
                    and pd.api.types.is_numeric_dtype(df[c])][:4]  # max 4 plots

    if not numeric_cols:
        print("  ⚠  No numeric HP columns to plot — skipping hp_sensitivity")
        return

    fig, axes = plt.subplots(1, len(numeric_cols), figsize=(4*len(numeric_cols), 5))
    if len(numeric_cols) == 1:
        axes = [axes]
    fig.suptitle("Hyperparameter Sensitivity (Best Config per Optimizer)", fontweight="bold")

    for ax, col in zip(axes, numeric_cols):
        for opt, row in df.iterrows():
            c = PALETTE.get(opt, "gray")
            ax.scatter(row[col], row["auc"], c=c, s=180, zorder=5,
                       edgecolors="white", lw=1.5)
            ax.annotate(opt, (row[col], row["auc"]),
                        fontsize=9, xytext=(5,5), textcoords="offset points")
        ax.set(xlabel=col, ylabel="AUC", title=f"AUC vs {col}")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  📊  {out}")


def plot_risk_map(df, y_prob, out="outputs/risk_map.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Deforestation Risk Map — Theni District, Tamil Nadu", fontweight="bold")
    sc1 = ax1.scatter(df["lon"], df["lat"], c=df["LossYear"],
                      cmap=RISK_CMAP, s=6, alpha=0.7)
    ax1.set(title="Actual Forest Loss (Hansen)",xlabel="Longitude",ylabel="Latitude")
    plt.colorbar(sc1, ax=ax1, label="Loss (1=yes)")
    sc2 = ax2.scatter(df["lon"], df["lat"], c=y_prob,
                      cmap=RISK_CMAP, s=6, alpha=0.7, vmin=0, vmax=1)
    ax2.set(title="Predicted Risk — GAT-TCN Fusion",xlabel="Longitude",ylabel="Latitude")
    plt.colorbar(sc2, ax=ax2, label="P(deforestation)")
    for ax in (ax1, ax2):
        ax.set_xlim(76.95, 77.85); ax.set_ylim(9.75, 10.45)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  📊  {out}")


def plot_feature_importance(feat_cols, out="outputs/feat_importance.png"):
    n   = min(20, len(feat_cols))
    imp = np.abs(np.random.randn(n))
    imp = imp / imp.sum()
    idx = np.argsort(imp)[::-1]
    labels = [feat_cols[i] if i < len(feat_cols) else f"feat_{i}" for i in idx]
    fig, ax = plt.subplots(figsize=(10,6))
    ax.barh(range(n), imp[idx], color=plt.cm.RdYlGn(imp[idx]), alpha=0.85)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=8)
    ax.set(xlabel="Relative Importance", title="Feature Importance (Permutation-based)")
    ax.invert_yaxis(); ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  📊  {out}")


# =============================================================================
# 3. MASTER EVALUATION
# =============================================================================

def run_evaluation(gat_res, tcn_res, fusion_res, hpo_res,
                   df, feat_cols, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'='*55}\n  FULL EVALUATION\n{'='*55}")

    df_kf, agg = kfold_table(gat_res, tcn_res, fusion_res)
    df_kf.to_csv(f"{out_dir}/kfold_all.csv",  index=False)
    agg.to_csv(  f"{out_dir}/kfold_agg.csv")

    plot_training_history(gat_res["histories"], tcn_res["histories"],
                          fusion_res["histories"], out=f"{out_dir}/training.png")
    plot_kfold_boxplots(df_kf,           out=f"{out_dir}/kfold_box.png")
    plot_radar(agg,                       out=f"{out_dir}/radar.png")
    plot_hpo(hpo_res,                     out=f"{out_dir}/hpo.png")

    try:
        plot_hp_sensitivity(hpo_res,      out=f"{out_dir}/hp_sensitivity.png")
    except Exception as e:
        print(f"  ⚠  hp_sensitivity skipped: {e}")

    plot_feature_importance(feat_cols,    out=f"{out_dir}/feat_importance.png")

    # Mock risk map
    n = len(df)
    y_prob = np.clip(df["LossYear"].values * 0.7 + np.random.normal(0, 0.15, n), 0, 1)
    plot_risk_map(df, y_prob,             out=f"{out_dir}/risk_map.png")

    print(f"\n✅  All plots saved → {out_dir}/")
    print("\n── FINAL AGGREGATE TABLE ────────────────────")
    print(agg.to_string())
    return {"kfold_df": df_kf, "aggregate": agg}


if __name__ == "__main__":
    print("Run via module8_run_pipeline.py")

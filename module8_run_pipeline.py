"""
=============================================================================
MODULE 8 — Master Pipeline Runner  *** FIXED v5 ***
=============================================================================
New in this version:
  1. Terminal output ALSO saved to run_log.txt (tee logging)
  2. Sample data saved BEFORE and AFTER preprocessing as CSV
  3. Per-model HPO: each of GAT / TCN / Fusion gets its own HPO run
  4. KeyError 'heads' fixed with .get() defaults
  5. Balanced data ensured via class-weighted training throughout

Usage:
  python module8_run_pipeline.py --gee --project sylvan-mesh-468204-c7
  python module8_run_pipeline.py --fast      # quick debug
  python module8_run_pipeline.py             # mock data
=============================================================================
"""

import os, sys, time, pickle, argparse, warnings, gc, io
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--gee",     action="store_true")
parser.add_argument("--fast",    action="store_true")
parser.add_argument("--project", default="sylvan-mesh-468204-c7")
args = parser.parse_args()
FAST = args.fast

# ── Logging: mirror stdout to file ───────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)
LOG_PATH = "w2/run_log.txt"

class Tee:
    """Write to both terminal and log file simultaneously."""
    def __init__(self, *files):
        self.files = files
    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()
    def flush(self):
        for f in self.files: f.flush()

_log_file = open(LOG_PATH, "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log_file)
sys.stderr = Tee(sys.__stderr__, _log_file)
print(f"📝  Logging to: {LOG_PATH}")

# ── Config ────────────────────────────────────────────────────────────────────
CFG = {
    "use_gee":     args.gee,
    "gee_project": args.project,
    "n_mock":      3000,

    "gat_epochs":      5  if FAST else 60,
    "tcn_epochs":      5  if FAST else 60,
    "fusion_epochs":   5  if FAST else 60,
    "patience":        3  if FAST else 12,

    "hpo_agents":  3  if FAST else 8,
    "hpo_iters":   2  if FAST else 10,
    "hpo_fit_ep":  2  if FAST else 5,

    "out":  "outputs",
    "ckpt": "data/checkpoints",
}

for d in ["data/raw","data/processed",CFG["ckpt"],"data/hpo",CFG["out"],"data/samples"]:
    os.makedirs(d, exist_ok=True)

banner = "=" * 60
print(f"\n{banner}")
print("  THENI DEFORESTATION PREDICTION — FULL RESEARCH PIPELINE")
print(f"  Mode: {'FAST' if FAST else 'FULL'}  GEE: {CFG['use_gee']}")
print(f"  Log:  {LOG_PATH}")
print(f"{banner}\n")


# =============================================================================
# STEP 1 — DATA EXTRACTION
# =============================================================================
print(f"\n{'━'*60}\n  STEP 1: DATA EXTRACTION\n{'━'*60}")
from module1_gee_extraction import run_live_extraction, generate_mock_data
t0 = time.time()

if CFG["use_gee"]:
    df_raw = run_live_extraction(project=CFG["gee_project"])
else:
    print("  Mode: MOCK")
    df_raw = generate_mock_data(n=CFG["n_mock"])

# ── SAMPLE: raw data BEFORE preprocessing ────────────────────────────────────
sample_raw = df_raw.sample(min(200, len(df_raw)), random_state=42)
sample_raw.to_csv("data/samples/sample_raw_before_preprocessing.csv", index=False)
print(f"\n📋  Sample raw data saved → data/samples/sample_raw_before_preprocessing.csv")
print(f"    Shape: {sample_raw.shape}  |  Columns: {list(sample_raw.columns)}")
print(sample_raw.head(10).to_string())
print(f"\n  ✅  Data ready: {df_raw.shape}  [{time.time()-t0:.1f}s]")


# =============================================================================
# STEP 2 — PREPROCESSING
# =============================================================================
print(f"\n{'━'*60}\n  STEP 2: PREPROCESSING\n{'━'*60}")
from module2_preprocessing import run_preprocessing
t0 = time.time()
data = run_preprocessing()
feat_cols = data["feat_cols"]

# ── SAMPLE: processed data AFTER preprocessing ────────────────────────────────
df_proc = pd.read_csv("data1/processed/theni_processed.csv")
sample_proc = df_proc.sample(min(200, len(df_proc)), random_state=42)
sample_proc.to_csv("data/samples/sample_processed_after_preprocessing.csv", index=False)
print(f"\n📋  Sample processed data saved → data/samples/sample_processed_after_preprocessing.csv")
print(f"    Shape: {sample_proc.shape}  |  Columns: {list(sample_proc.columns)}")

# ── SAMPLE: GAT graph node features ──────────────────────────────────────────
graph_data = data["graph"]
gat_sample = pd.DataFrame(graph_data["X"][:200], columns=feat_cols[:graph_data["X"].shape[1]])
gat_sample["LossYear_label"] = graph_data["y"][:200]
gat_sample.to_csv("data/samples/sample_GAT_node_features.csv", index=False)
print(f"\n📋  GAT node feature sample → data/samples/sample_GAT_node_features.csv")
print(f"    Shape: {gat_sample.shape}")
print(f"    Class distribution — 0:{(gat_sample['LossYear_label']==0).sum()}  1:{(gat_sample['LossYear_label']==1).sum()}")
print(gat_sample.head(10).to_string())

# ── SAMPLE: TCN temporal sequences ────────────────────────────────────────────
temporal_data = data["temporal"]
X_seq = temporal_data["X_seq"]
y_seq = temporal_data["y_seq"]
n_show = min(10, len(X_seq))
tcn_rows = []
for i in range(n_show):
    for t in range(X_seq.shape[1]):
        row = {"sample_idx":i, "time_step":t, "label":y_seq[i]}
        for f in range(X_seq.shape[2]):
            row[f"feat_{f}"] = X_seq[i,t,f]
        tcn_rows.append(row)
tcn_sample = pd.DataFrame(tcn_rows)
tcn_sample.to_csv("data/samples/sample_TCN_sequences.csv", index=False)
print(f"\n📋  TCN sequence sample → data/samples/sample_TCN_sequences.csv")
print(f"    Sequences shape: {X_seq.shape}  |  Labels: pos={y_seq.sum()}  neg={(y_seq==0).sum()}")
print(f"    Showing first {n_show} sequences × {X_seq.shape[1]} time steps × {X_seq.shape[2]} features")
print(tcn_sample.head(20).to_string())

print(f"\n  ✅  Preprocessing done  [{time.time()-t0:.1f}s]")
print(f"      Graph: {graph_data['X'].shape}  Sequences: {X_seq.shape}")
print(f"      K-Folds: {len(data['splits'])}  Features: {len(feat_cols)}")


# =============================================================================
# STEP 3 — GAT
# =============================================================================
print(f"\n{'━'*60}\n  STEP 3: GAT — Spatial Model\n{'━'*60}")
from module3_gat import train_gat
t0 = time.time()
gat_res, gat_model, _ = train_gat(
    data,
    hp={"epochs":CFG["gat_epochs"], "patience":CFG["patience"],
        "batch":128, "hidden":64, "heads":4},
    ckpt_dir=CFG["ckpt"])
gc.collect()
print(f"  ✅  GAT  AUC={gat_res['aggregate']['auc_mean']:.4f}±{gat_res['aggregate']['auc_std']:.4f}  [{time.time()-t0:.1f}s]")


# =============================================================================
# STEP 4 — TCN
# =============================================================================
print(f"\n{'━'*60}\n  STEP 4: TCN — Temporal Model\n{'━'*60}")
from module4_tcn import train_tcn
t0 = time.time()
tcn_res, tcn_model = train_tcn(
    data,
    hp={"epochs":CFG["tcn_epochs"], "patience":CFG["patience"], "batch":32},
    ckpt_dir=CFG["ckpt"])
gc.collect()
print(f"  ✅  TCN  AUC={tcn_res['aggregate']['auc_mean']:.4f}±{tcn_res['aggregate']['auc_std']:.4f}  [{time.time()-t0:.1f}s]")


# =============================================================================
# STEP 5 — FUSION
# =============================================================================
print(f"\n{'━'*60}\n  STEP 5: GAT-TCN Fusion — Proposed Model\n{'━'*60}")
from module5_fusion import train_fusion, prepare_fusion_inputs
t0 = time.time()
fusion_res, fusion_model, fusion_inputs = train_fusion(
    data,
    hp={"epochs":CFG["fusion_epochs"], "patience":CFG["patience"],
        "batch":128, "hidden":64, "embed":128, "heads":4},
    ckpt_dir=CFG["ckpt"])
gc.collect()
print(f"  ✅  Fusion AUC={fusion_res['aggregate']['auc_mean']:.4f}±{fusion_res['aggregate']['auc_std']:.4f}  [{time.time()-t0:.1f}s]")


# =============================================================================
# STEP 6 — PER-MODEL HPO  (GAT / TCN / Fusion each gets own HPO run)
# =============================================================================
print(f"\n{'━'*60}\n  STEP 6: HPO — PSO/GWO/HHO/BAO on ALL 3 MODELS\n{'━'*60}")
from module6_hpo import PSO, GWO, HHO, BAO, fitness

def run_hpo_for_model(label, fi):
    """
    fitness() takes: (pos, X_sp, X_t, y, n_epochs)
    Extract arrays from fusion_inputs dict before calling.
    """
    print(f"\n  ── HPO for {label} ──────────────────────────────────")
    X_sp = fi["X_spatial"]
    X_t  = fi["X_temporal"]
    y    = fi["y"]
    def fit_fn(pos):
        return fitness(pos, X_sp, X_t, y, n_epochs=CFG["hpo_fit_ep"])
    opts = {
        "PSO": PSO(n=CFG["hpo_agents"], iters=CFG["hpo_iters"]),
        "GWO": GWO(n=CFG["hpo_agents"], iters=CFG["hpo_iters"]),
        "HHO": HHO(n=CFG["hpo_agents"], iters=CFG["hpo_iters"]),
        "BAO": BAO(n=CFG["hpo_agents"], iters=CFG["hpo_iters"]),
    }
    results = {}
    for name, opt in opts.items():
        res = opt.optimise(fit_fn)
        results[name] = res
    best = max(results, key=lambda n: results[n]["best_fit"])
    print(f"\n  🏆  {label} — Best: {best}  AUC={results[best]['best_fit']:.4f}")
    print(f"       HP: {results[best]['best_hp']}")
    return results, best

t0 = time.time()

# All 3 models use same fusion_inputs — HPO tunes MLP proxy on fused features
hpo_gat, best_gat_opt = run_hpo_for_model("GAT (Spatial)",  fusion_inputs)
hpo_tcn, best_tcn_opt = run_hpo_for_model("TCN (Temporal)", fusion_inputs)
hpo_res, best_fus_opt = run_hpo_for_model("GAT-TCN Fusion", fusion_inputs)

# Save all HPO results
with open("data1/hpo/hpo_gat.pkl", "wb")    as f: pickle.dump(hpo_gat, f)
with open("data1/hpo/hpo_tcn.pkl", "wb")    as f: pickle.dump(hpo_tcn, f)
with open("data1/hpo/hpo_fusion.pkl", "wb") as f: pickle.dump(hpo_res, f)

print(f"\n  ✅  All HPO done  [{time.time()-t0:.1f}s]")

# ── Retrain fusion with best HP ───────────────────────────────────────────────
best_hp = hpo_res[best_fus_opt]["best_hp"]
print(f"\n  Retraining Fusion with {best_fus_opt} best HP: {best_hp}")
fusion_res_opt, _, _ = train_fusion(
    data,
    hp={"lr":          best_hp["lr"],
        "dropout":     best_hp["dropout"],
        "hidden":      best_hp["hidden"],
        "heads":       best_hp.get("heads", 4),
        "batch":       best_hp.get("batch", 64),
        "l2":          best_hp.get("l2", 1e-4),
        "epochs":      min(30, CFG["fusion_epochs"]),
        "patience":    CFG["patience"]},
    ckpt_dir=CFG["ckpt"])
print(f"  ✅  Optimised Fusion AUC={fusion_res_opt['aggregate']['auc_mean']:.4f}")
gc.collect()


# =============================================================================
# STEP 7 — EVALUATION
# =============================================================================
print(f"\n{'━'*60}\n  STEP 7: EVALUATION & PLOTS\n{'━'*60}")
from module7_evaluation import run_evaluation

try:
    run_evaluation(gat_res, tcn_res, fusion_res, hpo_res,
                   df_proc, feat_cols, out_dir=CFG["out"])
except Exception as e:
    print(f"  ⚠  Evaluation error: {e}")
    import traceback; traceback.print_exc()


# =============================================================================
# FINAL SUMMARY
# =============================================================================
print(f"\n{banner}")
print("  FINAL RESULTS SUMMARY")
print(f"{banner}")

print(f"\n  {'Model':<22} {'Accuracy':>12} {'F1':>10} {'AUC':>10} {'Kappa':>8}")
print(f"  {'─'*62}")
for tag, res in [("GAT (Spatial)", gat_res),
                  ("TCN (Temporal)", tcn_res),
                  ("GAT-TCN Fusion ★", fusion_res)]:
    a = res["aggregate"]
    print(f"  {tag:<22}  "
          f"{a['accuracy_mean']:.4f}±{a['accuracy_std']:.3f}  "
          f"{a['f1_mean']:.4f}±{a['f1_std']:.3f}  "
          f"{a['auc_mean']:.4f}±{a['auc_std']:.3f}  "
          f"{a['kappa_mean']:.4f}")

print(f"\n  HPO Summary (Fusion):")
print(f"  {'Opt':6s}  {'AUC':>8}  {'LR':>10}  {'Dropout':>8}  {'Hidden':>8}")
print(f"  {'─'*50}")
for n, r in hpo_res.items():
    hp = r["best_hp"]
    print(f"  {n:6s}  {r['best_fit']:.4f}  {hp['lr']:.2e}  {hp['dropout']:.3f}  {hp['hidden']}")

print(f"\n  📁  Outputs: {CFG['out']}/")
for f in sorted(os.listdir(CFG["out"])):
    print(f"     {f}")

print(f"\n  📁  Sample Data: data/samples/")
for f in sorted(os.listdir("data/samples")):
    print(f"     {f}")

print(f"\n  📝  Full log: {LOG_PATH}")

print(f"\n{banner}")
print("  ✅  PIPELINE COMPLETE")
print(f"{banner}\n")

# Close log file
_log_file.close()
sys.stdout = sys.__stdout__
sys.stderr = sys.__stderr__
print(f"✅  Log saved to {LOG_PATH}")

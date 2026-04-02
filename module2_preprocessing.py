"""
=============================================================================
MODULE 2 — Preprocessing  (FIXED v4 — Balanced + Clean)
=============================================================================
• KNN imputation
• Feature engineering (15 derived features)
• SMOTE-lite oversampling → exact 50/50 class balance
• StandardScaler normalisation
• Spatial graph (Delaunay, capped 2000 nodes)
• Temporal sequences (balanced 100 pos + 100 neg)
• Stratified 5-Fold splits
=============================================================================
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.model_selection import StratifiedKFold
from scipy.spatial import Delaunay

warnings.filterwarnings("ignore")
np.random.seed(42)

MAX_GRAPH_NODES = 2000


# =============================================================================
# 1. LOAD
# =============================================================================

def load_raw(path="data/raw/theni_pixels.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"✅  Loaded {df.shape[0]:,} × {df.shape[1]}")
    vc = df["LossYear"].value_counts()
    print(f"    Class 0={vc.get(0,0):,}  Class 1={vc.get(1,0):,}  "
          f"ratio={vc.get(1,0)/len(df):.2%}")
    return df


# =============================================================================
# 2. IMPUTE
# =============================================================================

def impute_missing(df):
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    miss = df[num_cols].isnull().sum()
    if miss.any():
        print(f"  Imputing {miss[miss>0].to_dict()}")
        df[num_cols] = KNNImputer(n_neighbors=5).fit_transform(df[num_cols])
    else:
        print("  No missing values.")
    return df


# =============================================================================
# 3. FEATURE ENGINEERING
# =============================================================================

def engineer_features(df):
    print("\n── Feature Engineering ──────────────────────")
    if "LULC" in df.columns and df["LULC"].nunique() > 1:
        dummies = pd.get_dummies(df["LULC"].astype(int), prefix="LULC")
        df = pd.concat([df.drop("LULC", axis=1), dummies], axis=1)
    elif "LULC" in df.columns:
        df = df.drop("LULC", axis=1)

    if "FireFreq" not in df.columns:
        df["FireFreq"] = 0.0

    slope_rad         = np.radians(df["Slope"].clip(0, 90))
    df["Ruggedness"]  = df["Elevation"] * np.sin(slope_rad)
    df["NorthFacing"] = np.cos(np.radians(df["Aspect"]))
    df["EastFacing"]  = np.sin(np.radians(df["Aspect"]))
    df["VCI"]         = ((df["NDVI"] - df["NDVI"].min()) /
                         (df["NDVI"].max() - df["NDVI"].min() + 1e-8))
    df["EVI_slope"]   = df["EVI"] * df["Slope"]
    df["NDVI_fire"]   = df["NDVI"] * df["FireFreq"]
    df["Access"]      = 1.0 / (df["RoadDist"].clip(lower=1) + 1)
    df["VulnScore"]   = ((1 - df["ProtectedArea"]) *
                         df["Access"] *
                         (1 - df["NDVI"].clip(-1, 1)))
    print(f"  Features after engineering: {df.shape[1]}")
    return df


# =============================================================================
# 4. BALANCE DATASET  (SMOTE-lite oversampling → 50/50)
# =============================================================================

def balance_dataset(df, random_state=42):
    """
    Oversample minority class with Gaussian jitter to reach 50/50 balance.
    Applied BEFORE normalisation so noise scales match raw feature ranges.
    """
    rng = np.random.default_rng(random_state)
    pos = df[df["LossYear"] == 1]
    neg = df[df["LossYear"] == 0]
    n_pos, n_neg = len(pos), len(neg)

    print(f"\n── Balancing Dataset ────────────────────────")
    print(f"  Before: pos={n_pos}  neg={n_neg}  ratio={n_pos/(n_pos+n_neg):.2%}")

    if n_pos == n_neg:
        print("  Already balanced.")
        return df.reset_index(drop=True)

    # Identify minority and majority
    if n_pos < n_neg:
        minority, majority = pos, neg
    else:
        minority, majority = neg, pos

    n_needed     = len(majority) - len(minority)
    numeric_cols = [c for c in minority.columns if c not in {"lat", "lon", "LossYear"}]

    # Oversample minority with tiny Gaussian noise
    oversampled = minority.sample(n=n_needed, replace=True,
                                  random_state=random_state).copy()
    noise_std   = minority[numeric_cols].std() * 0.05
    noise_std   = noise_std.clip(lower=1e-6)   # avoid zero-std columns
    oversampled[numeric_cols] += rng.normal(
        0, noise_std.values, oversampled[numeric_cols].shape
    )

    balanced = pd.concat([majority, minority, oversampled], ignore_index=True)
    balanced = balanced.sample(frac=1, random_state=random_state).reset_index(drop=True)

    vc = balanced["LossYear"].value_counts()
    print(f"  After:  pos={vc.get(1,0):,}  neg={vc.get(0,0):,}  "
          f"ratio={vc.get(1,0)/len(balanced):.2%}")
    return balanced


# =============================================================================
# 5. NORMALISE
# =============================================================================

SKIP = {"lat", "lon", "LossYear"}

def normalise(df, save_path="data/processed/scaler.pkl"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    feat_cols = [c for c in df.columns if c not in SKIP]
    scaler    = StandardScaler()
    df[feat_cols] = scaler.fit_transform(df[feat_cols])
    with open(save_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"  Scaler saved → {save_path}")
    return df, scaler, feat_cols


# =============================================================================
# 6. SPATIAL GRAPH  (for GAT)
# =============================================================================

def build_spatial_graph(df):
    print("\n── Spatial Graph ────────────────────────────")

    if len(df) > MAX_GRAPH_NODES:
        print(f"  Sub-sampling {len(df):,} → {MAX_GRAPH_NODES}")
        pos = df[df["LossYear"] == 1]
        neg = df[df["LossYear"] == 0]
        n_pos = int(MAX_GRAPH_NODES * len(pos) / len(df))
        n_neg = MAX_GRAPH_NODES - n_pos
        df = pd.concat([
            pos.sample(min(n_pos, len(pos)), random_state=42),
            neg.sample(min(n_neg, len(neg)), random_state=42)
        ]).reset_index(drop=True)
        print(f"  After sub-sample: {len(df)} nodes  pos={df['LossYear'].mean():.2%}")

    feat_cols = [c for c in df.columns if c not in SKIP]
    X      = df[feat_cols].values.astype(np.float32)
    y      = df["LossYear"].values.astype(np.int32)
    coords = df[["lat", "lon"]].values

    tri    = Delaunay(coords)
    rows_, cols_ = [], []
    for s in tri.simplices:
        for i in range(3):
            for j in range(3):
                if i != j:
                    rows_.append(s[i])
                    cols_.append(s[j])

    N   = len(df)
    adj = sp.coo_matrix(
        (np.ones(len(rows_)), (rows_, cols_)), shape=(N, N)
    ).tocsr()
    d_inv = np.power(np.array(adj.sum(1)).flatten() + 1e-8, -1)
    adj_n = sp.diags(d_inv).dot(adj)

    print(f"  Nodes={N}  Edges={adj.nnz}  Features={X.shape[1]}")
    print(f"  Label balance: pos={y.sum()}  neg={(y==0).sum()}  "
          f"ratio={y.mean():.2%}")
    return {
        "X":           X,
        "y":           y,
        "adj_norm":    adj_n,
        "adj_raw":     adj,
        "feature_cols":feat_cols,
        "coords":      coords,
    }


# =============================================================================
# 7. TEMPORAL SEQUENCES  (for TCN)
# =============================================================================

def build_temporal_sequences(
        ndvi_csv = "data/raw/ndvi_annual.csv",
        loss_csv = "data/raw/hansen_annual.csv",
        fire_csv = "data/raw/fire_monthly.csv",
        seq_len  = 5,
        target_n = 100) -> dict:
    """
    Build balanced temporal sequences: target_n positive + target_n negative.
    SyntaxError fix: removed broken nested ternary; replaced with clear if/else blocks.
    """
    print("\n── Temporal Sequences ───────────────────────")
    rng     = np.random.default_rng(42)
    all_yrs = list(range(2001, 2025))

    # ── load CSVs ─────────────────────────────────────────────────────────────
    if os.path.exists(ndvi_csv):
        ndvi_df = pd.read_csv(ndvi_csv)
    else:
        ndvi_df = pd.DataFrame({
            "year":     list(range(2014, 2024)),
            "ndvi_mean":0.60 + rng.normal(0, .04, 10)
        })

    if os.path.exists(loss_csv):
        loss_df = pd.read_csv(loss_csv)
    else:
        loss_df = pd.DataFrame({
            "year":    all_yrs,
            "loss_ha": np.abs(rng.normal(55, 30, len(all_yrs)))
        })

    if os.path.exists(fire_csv):
        fire_df  = pd.read_csv(fire_csv)
        fire_df["year"] = fire_df["date"].str[:4].astype(int)
        fire_ann = fire_df.groupby("year")["fire_count"].sum().reset_index()
    else:
        fire_ann = pd.DataFrame({
            "year":       all_yrs,
            "fire_count": rng.poisson(15, len(all_yrs))
        })

    merged = (pd.DataFrame({"year": all_yrs})
                .merge(ndvi_df[["year", "ndvi_mean"]],  on="year", how="left")
                .merge(loss_df[["year", "loss_ha"]],    on="year", how="left")
                .merge(fire_ann[["year","fire_count"]], on="year", how="left")
                .ffill().fillna(0))

    feats  = merged[["ndvi_mean","loss_ha","fire_count"]].values.astype(np.float32)
    scaler = StandardScaler()
    feats  = scaler.fit_transform(feats)

    # ── build raw sliding-window sequences ────────────────────────────────────
    T = len(feats)
    raw_seqs, raw_labels = [], []
    for i in range(T - seq_len):
        raw_seqs.append(feats[i: i + seq_len])
        raw_labels.append(1 if merged["loss_ha"].iloc[i + seq_len] > 0 else 0)

    X_raw = np.array(raw_seqs,   dtype=np.float32)
    y_raw = np.array(raw_labels, dtype=np.int32)

    pos_idx = np.where(y_raw == 1)[0]
    neg_idx = np.where(y_raw == 0)[0]
    print(f"  Raw sequences: {X_raw.shape}  "
          f"pos={len(pos_idx)}  neg={len(neg_idx)}")

    # ── oversample positives ──────────────────────────────────────────────────
    if len(pos_idx) > 0:
        chosen = rng.choice(pos_idx, target_n, replace=True)
        X_pos  = (X_raw[chosen] +
                  rng.normal(0, 0.05, (target_n, seq_len, 3)).astype(np.float32))
        y_pos  = np.ones(target_n, dtype=np.int32)
    else:
        # No real positive sequences — create synthetic ones
        # (high loss_ha channel = index 1, low ndvi = index 0)
        X_pos        = np.zeros((target_n, seq_len, 3), dtype=np.float32)
        X_pos[:,:,0] = -1.0   # low NDVI (scaled)
        X_pos[:,:,1] =  2.0   # high loss
        X_pos[:,:,2] =  1.5   # fire
        X_pos       += rng.normal(0, 0.1, X_pos.shape).astype(np.float32)
        y_pos        = np.ones(target_n, dtype=np.int32)

    # ── oversample negatives ──────────────────────────────────────────────────
    if len(neg_idx) > 0:
        chosen = rng.choice(neg_idx, target_n, replace=True)
        X_neg  = (X_raw[chosen] +
                  rng.normal(0, 0.05, (target_n, seq_len, 3)).astype(np.float32))
        y_neg  = np.zeros(target_n, dtype=np.int32)
    else:
        # No real negative sequences — create synthetic ones
        X_neg        = np.zeros((target_n, seq_len, 3), dtype=np.float32)
        X_neg[:,:,0] =  1.5   # high NDVI
        X_neg[:,:,1] = -0.8   # low loss
        X_neg[:,:,2] = -0.5   # low fire
        X_neg       += rng.normal(0, 0.1, X_neg.shape).astype(np.float32)
        y_neg        = np.zeros(target_n, dtype=np.int32)

    # ── combine & shuffle ─────────────────────────────────────────────────────
    X_bal = np.concatenate([X_pos, X_neg], axis=0)
    y_bal = np.concatenate([y_pos, y_neg], axis=0)
    perm  = rng.permutation(len(y_bal))
    X_bal = X_bal[perm]
    y_bal = y_bal[perm]

    print(f"  Balanced sequences: {X_bal.shape}  "
          f"pos={y_bal.sum()}  neg={(y_bal==0).sum()}  "
          f"ratio={y_bal.mean():.2%}")
    return {"X_seq": X_bal, "y_seq": y_bal,
            "scaler": scaler, "merged": merged}


# =============================================================================
# 8. K-FOLD SPLITS
# =============================================================================

def make_kfold_splits(X, y, n_splits=5, save_path="data/processed/kfold.pkl"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # Ensure enough samples per class for requested splits
    min_class = int(np.bincount(y).min())
    n_splits  = max(2, min(n_splits, min_class))
    skf    = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    splits = list(skf.split(X, y))
    print(f"\n── Stratified {n_splits}-Fold ───────────────────────")
    for i, (tr, vl) in enumerate(splits):
        print(f"  Fold {i+1}: train={len(tr):,} (pos={y[tr].mean():.2%})  "
              f"val={len(vl):,} (pos={y[vl].mean():.2%})")
    with open(save_path, "wb") as f:
        pickle.dump(splits, f)
    return splits


# =============================================================================
# 9. MASTER PIPELINE
# =============================================================================

def run_preprocessing(raw_csv="data/raw/theni_pixels.csv",
                      save_dir="data/processed") -> dict:
    os.makedirs(save_dir, exist_ok=True)

    df = load_raw(raw_csv)
    df = impute_missing(df)
    df = engineer_features(df)
    df = balance_dataset(df)           # ← 50/50 balance BEFORE normalising
    df, scaler, feat_cols = normalise(df, f"{save_dir}/scaler.pkl")
    df.to_csv(f"{save_dir}/theni_processed.csv", index=False)

    graph    = build_spatial_graph(df)
    with open(f"{save_dir}/graph.pkl",   "wb") as f: pickle.dump(graph,    f)

    temporal = build_temporal_sequences()
    with open(f"{save_dir}/temporal.pkl","wb") as f: pickle.dump(temporal, f)

    splits   = make_kfold_splits(graph["X"], graph["y"],
                                  save_path=f"{save_dir}/kfold.pkl")
    print(f"\n✅  Preprocessing done → {save_dir}/")
    return {
        "df":        df,
        "graph":     graph,
        "temporal":  temporal,
        "splits":    splits,
        "feat_cols": feat_cols,
        "scaler":    scaler,
    }


# =============================================================================
if __name__ == "__main__":
    import sys; sys.path.insert(0, ".")
    if not os.path.exists("data/raw/theni_pixels.csv"):
        from module1_gee_extraction import generate_mock_data
        generate_mock_data()
    data = run_preprocessing()
    print("Graph:", data["graph"]["X"].shape)
    print("Seqs:",  data["temporal"]["X_seq"].shape)
    print("Folds:", len(data["splits"]))

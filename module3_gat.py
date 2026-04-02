"""
=============================================================================
MODULE 3 — Graph Attention Network (GAT)  *** MAC-SAFE VERSION ***
=============================================================================
ROOT CAUSE OF KILL:
  Dense GAT builds (N×N) attention matrix per head.
  N=2000 nodes × 8 heads × float32 = 2000×2000×8×4 bytes = 128 MB
  just for attention weights — plus TF gradient tape = OOM → killed.

FIX — Mini-Batch Neighbourhood GAT:
  Instead of full-graph dense attention, we:
  1. Build a k-NN neighbour list (k=16) per node  → CPU only, tiny RAM
  2. For each training BATCH of nodes (batch=128):
       gather node + its 16 neighbours → shape (128, 17, F)
       run lightweight MHA over 17 tokens  → (128, embed)
  3. Dense classification head → sigmoid
  This is equivalent to 1-hop GAT but memory is O(batch × k) not O(N²).

Architecture:
  Input      : (batch, k+1, F)   — node + k neighbours
  Linear proj: Dense(hidden)
  MHA(heads) : 4 heads × (hidden/4) key-dim  — neighbourhood attention
  LayerNorm + FFN
  GlobalPool → Dense(64) → Dense(1, sigmoid)
=============================================================================
"""

import os, pickle, warnings
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import scipy.sparse as sp
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, cohen_kappa_score,
                              confusion_matrix, classification_report)

warnings.filterwarnings("ignore")
tf.random.set_seed(42)

K_NEIGHBOURS = 16    # neighbours per node
BATCH_NODES  = 128   # nodes per mini-batch  ← keeps peak RAM < 50 MB


# =============================================================================
# 1. BUILD NEIGHBOURHOOD TENSOR  (CPU, done once)
# =============================================================================

def build_neighbourhood_tensor(X: np.ndarray,
                                 adj: sp.csr_matrix,
                                 k: int = K_NEIGHBOURS) -> np.ndarray:
    """
    For each node i, collect its top-k neighbours from adj.
    Returns X_nbr of shape (N, k+1, F):
      X_nbr[i, 0, :] = node i's own features
      X_nbr[i, 1:, :] = features of up to k neighbours (zero-padded)
    Memory: N × (k+1) × F × 4 bytes
            2000 × 17 × 29 × 4 = ~4 MB  ✅
    """
    N, F = X.shape
    X_nbr = np.zeros((N, k + 1, F), dtype=np.float32)
    X_nbr[:, 0, :] = X   # self

    adj_dense = adj.toarray()
    for i in range(N):
        nbrs = np.where(adj_dense[i] > 0)[0]
        if len(nbrs) == 0:
            continue
        # Take up to k neighbours; if fewer, repeat
        chosen = nbrs[:k] if len(nbrs) >= k else \
                 np.pad(nbrs, (0, k - len(nbrs)), mode="wrap")
        X_nbr[i, 1:, :] = X[chosen[:k]]

    print(f"  Neighbourhood tensor: {X_nbr.shape}  "
          f"({X_nbr.nbytes / 1e6:.1f} MB)")
    return X_nbr


# =============================================================================
# 2. MINI-BATCH GAT MODEL
# =============================================================================

def build_minibatch_gat(n_feat: int,
                          k:      int   = K_NEIGHBOURS,
                          hidden: int   = 64,
                          heads:  int   = 4,
                          dropout:float = 0.3,
                          l2:     float = 1e-4) -> Model:
    """
    Input  : (batch, k+1, n_feat)
    Output : (batch, 1)  sigmoid probability
    """
    inp = keras.Input(shape=(k + 1, n_feat), name="nbr_input")

    # Linear projection
    x = layers.Dense(hidden, activation="relu",
                       kernel_regularizer=keras.regularizers.l2(l2),
                       name="proj")(inp)                     # (B, k+1, hidden)

    # Multi-head self-attention over neighbourhood tokens
    attn_out = layers.MultiHeadAttention(
        num_heads=heads, key_dim=hidden // heads,
        dropout=dropout, name="nbr_attention"
    )(x, x)                                                  # (B, k+1, hidden)
    x = layers.LayerNormalization(name="ln1")(x + attn_out)

    # Feed-forward
    ff = layers.Dense(hidden * 2, activation="gelu")(x)
    ff = layers.Dropout(dropout)(ff)
    ff = layers.Dense(hidden)(ff)
    x  = layers.LayerNormalization(name="ln2")(x + ff)       # (B, k+1, hidden)

    # Pool over neighbourhood
    x = layers.GlobalAveragePooling1D(name="pool")(x)        # (B, hidden)

    # Classification head
    x = layers.Dense(64, activation="relu",
                       kernel_regularizer=keras.regularizers.l2(l2),
                       name="fc1")(x)
    x = layers.BatchNormalization(name="bn")(x)
    x = layers.Dropout(dropout, name="drop")(x)
    x = layers.Dense(32, activation="relu", name="fc2")(x)
    out = layers.Dense(1, activation="sigmoid", name="output")(x)

    return Model(inp, out, name="MiniBatch_GAT")


# =============================================================================
# 3. MINI-BATCH DATA GENERATOR
# =============================================================================

def make_batches(X_nbr: np.ndarray, y: np.ndarray,
                  indices: np.ndarray, batch_size: int,
                  shuffle: bool = True):
    """Yield (X_batch, y_batch) mini-batches from given indices."""
    idx = indices.copy()
    if shuffle:
        np.random.shuffle(idx)
    for start in range(0, len(idx), batch_size):
        b = idx[start: start + batch_size]
        yield X_nbr[b], y[b].astype(np.float32)


# =============================================================================
# 4. TRAIN ONE FOLD
# =============================================================================

def _class_weights(y):
    n, p = (y==0).sum(), (y==1).sum()
    t = n + p
    return {0: t/(2*n+1e-8), 1: t/(2*p+1e-8)}


def train_fold_gat(model, X_nbr, y, tr, vl,
                    lr=1e-3, epochs=80, batch=128,
                    patience=15, ckpt_dir="data/checkpoints",
                    fold=1) -> dict:
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt  = f"{ckpt_dir}/gat_fold{fold}_best.weights.h5"
    cw    = _class_weights(y[tr])

    model.compile(
        optimizer = keras.optimizers.Adam(lr, clipnorm=1.0),
        loss      = keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics   = ["accuracy",
                     keras.metrics.AUC(name="auc"),
                     keras.metrics.Precision(name="prec"),
                     keras.metrics.Recall(name="rec")]
    )

    # Build tf.data pipelines  — avoids Python-loop overhead
    X_tr = X_nbr[tr].astype(np.float32)
    y_tr = y[tr].astype(np.float32)
    X_vl = X_nbr[vl].astype(np.float32)
    y_vl = y[vl].astype(np.float32)

    train_ds = (tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
                  .shuffle(len(tr), seed=42)
                  .batch(batch)
                  .prefetch(tf.data.AUTOTUNE))
    val_ds   = (tf.data.Dataset.from_tensor_slices((X_vl, y_vl))
                  .batch(batch)
                  .prefetch(tf.data.AUTOTUNE))

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_auc", patience=patience,
            mode="max", restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(
            ckpt, monitor="val_auc", save_best_only=True,
            save_weights_only=True, mode="max"),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6, verbose=0),
    ]

    hist = model.fit(
        train_ds,
        validation_data = val_ds,
        epochs          = epochs,
        class_weight    = cw,
        callbacks       = callbacks,
        verbose         = 1,
    )
    return hist.history


# =============================================================================
# 5. EVALUATION
# =============================================================================

def eval_gat(model, X_nbr, y, vl, fold=0) -> dict:
    prob   = model.predict(X_nbr[vl], verbose=0, batch_size=256)[:, 0]
    y_pred = (prob > 0.5).astype(int)
    y_true = y[vl]

    m = {
        "fold":      fold,
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "auc":       roc_auc_score(y_true, prob) if len(np.unique(y_true))>1 else 0.5,
        "kappa":     cohen_kappa_score(y_true, y_pred),
        "cm":        confusion_matrix(y_true, y_pred).tolist(),
    }
    print(f"\n  ── GAT Fold {fold} ──────────────────────────────")
    for k, v in m.items():
        if k not in ("cm","fold"):
            print(f"    {k:10s}: {v:.4f}")
    print(classification_report(y_true, y_pred,
          target_names=["No Loss","Forest Loss"], zero_division=0))
    return m


# =============================================================================
# 6. FULL K-FOLD TRAINING
# =============================================================================

def _aggregate(metrics):
    keys = ["accuracy","precision","recall","f1","auc","kappa"]
    return {f"{k}_{s}": fn([m[k] for m in metrics])
            for k in keys for s,fn in [("mean",np.mean),("std",np.std)]}


def _print_agg(tag, agg):
    print(f"\n{'='*55}\n  {tag} AGGREGATE\n{'='*55}")
    for k,v in agg.items(): print(f"  {k:25s}: {v:.4f}")


def train_gat(data: dict, hp: dict = None,
               ckpt_dir="data/checkpoints") -> tuple:
    default_hp = dict(hidden=64, heads=4, dropout=0.3, l2=1e-4,
                       lr=1e-3, epochs=80, batch=128, patience=15,
                       k_nbr=K_NEIGHBOURS)
    if hp: default_hp.update(hp)
    hp = default_hp

    graph  = data["graph"]
    X      = graph["X"];   y = graph["y"]
    splits = data["splits"]

    print(f"\n{'='*55}\n  GAT Mini-Batch — {len(splits)}-Fold\n  HP={hp}\n{'='*55}")

    # Build neighbourhood tensor ONCE
    X_nbr = build_neighbourhood_tensor(X, graph["adj_raw"], hp["k_nbr"])

    all_m, all_h = [], []
    model = None

    for fi, (tr, vl) in enumerate(splits):
        print(f"\n▶  Fold {fi+1}/{len(splits)}")
        tf.keras.backend.clear_session()   # free GPU/CPU memory between folds

        model = build_minibatch_gat(
            n_feat  = X.shape[1],
            k       = hp["k_nbr"],
            hidden  = hp["hidden"],
            heads   = hp["heads"],
            dropout = hp["dropout"],
            l2      = hp["l2"]
        )
        print(f"  Params: {model.count_params():,}")

        hist = train_fold_gat(
            model, X_nbr, y, tr, vl,
            hp["lr"], hp["epochs"], hp["batch"],
            hp["patience"], ckpt_dir, fold=fi+1
        )
        m = eval_gat(model, X_nbr, y, vl, fold=fi+1)
        all_m.append(m); all_h.append(hist)
        model.save_weights(f"{ckpt_dir}/gat_fold{fi+1}_final.weights.h5")

    agg = _aggregate(all_m)
    _print_agg("GAT", agg)

    results = {"fold_metrics":all_m,"histories":all_h,"aggregate":agg,"hp":hp}
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(f"{ckpt_dir}/gat_results.pkl","wb") as f: pickle.dump(results, f)

    # Return adj_dense placeholder (not used in mini-batch mode)
    return results, model, None


# =============================================================================
if __name__ == "__main__":
    import sys; sys.path.insert(0,".")
    if not os.path.exists("data/processed/graph.pkl"):
        from module1_gee_extraction import generate_mock_data
        from module2_preprocessing   import run_preprocessing
        generate_mock_data(); data = run_preprocessing()
    else:
        with open("data1/processed/graph.pkl", "rb") as f: g  = pickle.load(f)
        with open("data1/processed/kfold.pkl", "rb") as f: sp = pickle.load(f)
        with open("data1/processed/temporal.pkl", "rb") as f: t = pickle.load(f)
        data = {"graph":g,"splits":sp,"temporal":t}

    results, gat_model, _ = train_gat(data, hp={"epochs":10})
    print("\n✅  GAT done.")

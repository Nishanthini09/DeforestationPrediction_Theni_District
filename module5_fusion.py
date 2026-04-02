"""
=============================================================================
MODULE 5 — GAT-TCN Fusion  (Proposed Model)  *** MAC-SAFE VERSION ***
=============================================================================
Uses same mini-batch neighbourhood input as module3_gat.
Both branches operate on batches — no full-graph matrices.
=============================================================================
"""

import os, pickle, warnings
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, cohen_kappa_score,
                              confusion_matrix, classification_report)
import scipy.sparse as sp

warnings.filterwarnings("ignore")
tf.random.set_seed(42)


# =============================================================================
# 1. SPATIAL BRANCH  (neighbourhood MHA — same as module3)
# =============================================================================

class SpatialBranch(layers.Layer):
    def __init__(self, hidden=64, embed=128, heads=4, dropout=0.3, **kwargs):
        super().__init__(**kwargs)
        self.proj = layers.Dense(hidden, activation="relu")
        self.mha  = layers.MultiHeadAttention(num_heads=heads,
                                               key_dim=hidden//heads,
                                               dropout=dropout)
        self.ln1  = layers.LayerNormalization(epsilon=1e-6)
        self.ffn  = keras.Sequential([layers.Dense(hidden*2, activation="gelu"),
                                       layers.Dropout(dropout),
                                       layers.Dense(hidden)])
        self.ln2  = layers.LayerNormalization(epsilon=1e-6)
        self.pool = layers.GlobalAveragePooling1D()
        self.out  = layers.Dense(embed, activation="relu")
        self.bn   = layers.BatchNormalization()

    def call(self, x, training=False):
        x    = self.proj(x)
        attn = self.mha(x, x, x, training=training)
        x    = self.ln1(x + attn)
        x    = self.ln2(x + self.ffn(x, training=training))
        x    = self.pool(x)
        return self.bn(self.out(x), training=training)


# =============================================================================
# 2. TEMPORAL BRANCH  (dilated TCN)
# =============================================================================

class TemporalBranch(layers.Layer):
    def __init__(self, filters=32, embed=128, levels=4, dropout=0.2, **kwargs):
        super().__init__(**kwargs)
        self.convs  = [layers.Conv1D(filters, 3, dilation_rate=2**i,
                                      padding="causal", activation="relu")
                        for i in range(levels)]
        self.bns    = [layers.BatchNormalization() for _ in range(levels)]
        self.drop   = layers.SpatialDropout1D(dropout)
        self.pool   = layers.GlobalAveragePooling1D()
        self.out    = layers.Dense(embed, activation="relu")
        self.bn_out = layers.BatchNormalization()

    def call(self, x, training=False):
        for conv, bn in zip(self.convs, self.bns):
            x = bn(conv(x), training=training)
        x = self.drop(x, training=training)
        x = self.pool(x)
        return self.bn_out(self.out(x), training=training)


# =============================================================================
# 3. CROSS-ATTENTION FUSION
# =============================================================================

class CrossAttnFusion(layers.Layer):
    def __init__(self, embed=128, heads=4, **kwargs):
        super().__init__(**kwargs)
        self.mha = layers.MultiHeadAttention(num_heads=heads,
                                              key_dim=embed//heads, dropout=0.1)
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)
        self.ffn = keras.Sequential([layers.Dense(embed*2, activation="gelu"),
                                      layers.Dropout(0.1),
                                      layers.Dense(embed)])

    def call(self, sp_emb, tmp_emb, training=False):
        q    = tf.expand_dims(sp_emb,  1)
        k    = tf.expand_dims(tmp_emb, 1)
        attn = tf.squeeze(self.mha(q, k, k, training=training), 1)
        x    = self.ln1(attn + sp_emb)
        return self.ln2(x + self.ffn(x, training=training))


# =============================================================================
# 4. FULL FUSION MODEL
# =============================================================================

def build_fusion(n_sp_feat, k_nbr=16, seq_len=5, n_tmp_feat=3,
                  embed=128, hidden=64, heads=4,
                  dropout=0.3, l2=1e-4) -> Model:

    sp_in  = keras.Input(shape=(k_nbr+1, n_sp_feat), name="spatial")
    tmp_in = keras.Input(shape=(seq_len,  n_tmp_feat), name="temporal")

    sp_emb  = SpatialBranch( hidden=hidden, embed=embed, heads=heads,
                               dropout=dropout, name="sp_branch")(sp_in)
    tmp_emb = TemporalBranch(filters=hidden//2, embed=embed, levels=4,
                              dropout=dropout, name="tmp_branch")(tmp_in)
    fused   = CrossAttnFusion(embed=embed, heads=heads,
                               name="cross_attn")(sp_emb, tmp_emb)

    cat = layers.Concatenate()([sp_emb, tmp_emb, fused])  # (B, 3*embed)

    x = layers.Dense(256, activation="gelu",
                      kernel_regularizer=keras.regularizers.l2(l2))(cat)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation="gelu",
                      kernel_regularizer=keras.regularizers.l2(l2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout*0.5)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid", name="output")(x)

    return Model(inputs=[sp_in, tmp_in], outputs=out, name="GAT_TCN_Fusion")


# =============================================================================
# 5. PREPARE ALIGNED INPUTS
# =============================================================================

def prepare_fusion_inputs(graph: dict, temporal: dict,
                            k_nbr: int = 16) -> dict:
    from module3_gat import build_neighbourhood_tensor
    print("\n── Fusion Input Alignment ───────────────────")

    X_nbr = build_neighbourhood_tensor(graph["X"], graph["adj_raw"], k_nbr)
    y_sp  = graph["y"]

    X_seq = temporal["X_seq"]
    y_seq = temporal["y_seq"]
    N     = len(y_sp)
    M     = len(X_seq)

    # Tile/sample temporal sequences to match N spatial nodes
    if M < N:
        reps  = (N // M) + 1
        noise = np.random.normal(0, 0.05, (reps*M, X_seq.shape[1], X_seq.shape[2]))
        X_seq2 = (np.tile(X_seq,(reps,1,1)) + noise)[:N].astype(np.float32)
        y_seq2 = np.tile(y_seq, reps)[:N]
    else:
        idx    = np.random.choice(M, N, replace=False)
        X_seq2 = X_seq[idx]; y_seq2 = y_seq[idx]

    y_fused = np.clip(y_sp + y_seq2, 0, 1)
    print(f"  X_spatial : {X_nbr.shape}")
    print(f"  X_temporal: {X_seq2.shape}")
    print(f"  y_fused   : {y_fused.shape}  pos={y_fused.mean():.2%}")

    return {"X_spatial": X_nbr, "X_temporal": X_seq2, "y": y_fused,
            "n_sp_feat":  X_nbr.shape[2],
            "seq_len":    X_seq.shape[1],
            "n_tmp_feat": X_seq.shape[2]}


# =============================================================================
# 6. TRAIN & EVALUATE
# =============================================================================

def _cw(y):
    n,p=((y==0).sum(),(y==1).sum()); t=n+p
    return {0:t/(2*n+1e-8), 1:t/(2*p+1e-8)}


def _eval(model, X_sp, X_t, y_vl, fold):
    prob   = model.predict([X_sp, X_t], verbose=0, batch_size=256)[:,0]
    y_pred = (prob>0.5).astype(int)
    m = {"fold":fold,
         "accuracy": accuracy_score(y_vl,y_pred),
         "precision":precision_score(y_vl,y_pred,zero_division=0),
         "recall":   recall_score(y_vl,y_pred,zero_division=0),
         "f1":       f1_score(y_vl,y_pred,zero_division=0),
         "auc":      roc_auc_score(y_vl,prob) if len(np.unique(y_vl))>1 else 0.5,
         "kappa":    cohen_kappa_score(y_vl,y_pred),
         "cm":       confusion_matrix(y_vl,y_pred).tolist()}
    print(f"\n  ── Fusion Fold {fold} ──────────────────────────")
    for k,v in m.items():
        if k not in ("cm","fold"): print(f"    {k:10s}: {v:.4f}")
    print(classification_report(y_vl,y_pred,
          target_names=["No Loss","Forest Loss"],zero_division=0))
    return m


def train_fusion(data: dict, hp: dict = None,
                  ckpt_dir="data/checkpoints") -> tuple:
    default_hp = dict(embed=128, hidden=64, heads=4, dropout=0.3,
                       l2=1e-4, lr=5e-4, epochs=80, batch=128,
                       patience=15, k_nbr=16)
    if hp: default_hp.update(hp)
    hp = default_hp

    fi     = prepare_fusion_inputs(data["graph"], data["temporal"], hp["k_nbr"])
    X_sp   = fi["X_spatial"]; X_t = fi["X_temporal"]; y = fi["y"]

    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(X_sp, y))

    print(f"\n{'='*55}\n  FUSION — 5-Fold  |  HP={hp}\n{'='*55}")

    all_m, all_h = [], []
    model = None

    for fold,(tr,vl) in enumerate(splits):
        print(f"\n▶  Fold {fold+1}/5")
        tf.keras.backend.clear_session()

        model = build_fusion(fi["n_sp_feat"], hp["k_nbr"],
                              fi["seq_len"], fi["n_tmp_feat"],
                              hp["embed"], hp["hidden"],
                              hp["heads"], hp["dropout"], hp["l2"])
        print(f"  Params: {model.count_params():,}")

        model.compile(
            optimizer=keras.optimizers.Adam(hp["lr"], clipnorm=1.0),
            loss=keras.losses.BinaryCrossentropy(label_smoothing=0.05),
            metrics=["accuracy", keras.metrics.AUC(name="auc"),
                     keras.metrics.Precision(name="prec"),
                     keras.metrics.Recall(name="rec")])

        cbs = [
            keras.callbacks.EarlyStopping(monitor="val_auc", patience=hp["patience"],
                                           mode="max", restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                               patience=7, min_lr=1e-6),
            keras.callbacks.ModelCheckpoint(
                f"{ckpt_dir}/fusion_fold{fold+1}.keras",
                monitor="val_auc", save_best_only=True, mode="max"),
        ]
        os.makedirs(ckpt_dir, exist_ok=True)

        hist = model.fit(
            [X_sp[tr], X_t[tr]], y[tr],
            validation_data=([X_sp[vl], X_t[vl]], y[vl]),
            epochs=hp["epochs"], batch_size=hp["batch"],
            class_weight=_cw(y[tr]), callbacks=cbs, verbose=1)

        m = _eval(model, X_sp[vl], X_t[vl], y[vl], fold+1)
        all_m.append(m); all_h.append(hist.history)

    def _agg(ms):
        ks=["accuracy","precision","recall","f1","auc","kappa"]
        return {f"{k}_{s}":fn([m[k] for m in ms])
                for k in ks for s,fn in [("mean",np.mean),("std",np.std)]}

    agg = _agg(all_m)
    print(f"\n{'='*55}\n  FUSION AGGREGATE\n{'='*55}")
    for k,v in agg.items(): print(f"  {k:25s}: {v:.4f}")

    results = {"fold_metrics":all_m,"histories":all_h,"aggregate":agg,"hp":hp}
    with open(f"{ckpt_dir}/fusion_results.pkl","wb") as f: pickle.dump(results,f)
    return results, model, fi


if __name__ == "__main__":
    import sys; sys.path.insert(0,".")
    with open("data1/processed/graph.pkl", "rb") as f: g=pickle.load(f)
    with open("data1/processed/temporal.pkl", "rb") as f: t=pickle.load(f)
    data={"graph":g,"temporal":t}
    results,model,fi=train_fusion(data, hp={"epochs":5})
    model.summary()
    print("\n✅  Fusion done.")

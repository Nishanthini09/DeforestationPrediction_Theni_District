"""
=============================================================================
MODULE 6 — Hyperparameter Optimisation  (PSO | GWO | HHO | BAO)
=============================================================================
FIX: Previous HPO returned AUC=0.0 for all optimizers because:
  1. fitness() used build_fusion() which imported from module5_fusion
     but module5 calls prepare_fusion_inputs() which called
     build_neighbourhood_tensor() — all crashed silently → returned 0.0
  2. No error printing in fitness()

FIX: Use a standalone simple MLP fitness function that is self-contained,
then after finding best HP, apply them to the full fusion model.
=============================================================================
"""

import os, time, pickle, warnings
import numpy as np
import tensorflow as tf
from tensorflow import keras

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── Search space ──────────────────────────────────────────────────────────────
DIM         = 5
#  dim0: log10(lr)     ∈ [-4, -2]
#  dim1: dropout       ∈ [0.1, 0.6]
#  dim2: hidden index  → {32, 64, 128, 256}
#  dim3: log10(l2)     ∈ [-5, -3]
#  dim4: batch index   → {32, 64, 128}

LB = np.array([-4.0, 0.1, 0.0, -5.0, 0.0])
UB = np.array([-2.0, 0.6, 3.0, -3.0, 2.0])

HIDDEN_OPTS = [32, 64, 128, 256]
BATCH_OPTS  = [32, 64, 128]


def decode(pos: np.ndarray) -> dict:
    p = np.clip(pos, LB, UB)
    return {
        "lr":      float(10 ** p[0]),
        "dropout": float(np.clip(p[1], 0.1, 0.6)),
        "hidden":  HIDDEN_OPTS[int(round(np.clip(p[2], 0, 3)))],
        "l2":      float(10 ** p[3]),
        "batch":   BATCH_OPTS[int(round(np.clip(p[4], 0, 2)))],
    }


# =============================================================================
# FITNESS FUNCTION — standalone, no external imports that can crash
# =============================================================================

def fitness(pos: np.ndarray, X_sp: np.ndarray, X_t: np.ndarray,
             y: np.ndarray, n_epochs: int = 5) -> float:
    """
    Train a small MLP proxy on fused features.
    Returns val AUC.  Fully self-contained — no imports from other modules.
    """
    hp = decode(pos)

    try:
        tf.keras.backend.clear_session()

        N = len(y)
        # Quick 75/25 split — stratified
        from sklearn.model_selection import train_test_split
        idx     = np.arange(N)
        tr, vl  = train_test_split(idx, test_size=0.25, stratify=y,
                                    random_state=42)

        # Flatten inputs
        X_sp_flat = X_sp.reshape(N, -1)   # (N, k+1, F) → (N, (k+1)*F)
        X_t_flat  = X_t.reshape(N, -1)    # (N, T, F)   → (N, T*F)
        X_combined= np.concatenate([X_sp_flat, X_t_flat], axis=1).astype(np.float32)

        # Build simple MLP proxy
        inp = keras.Input(shape=(X_combined.shape[1],))
        x   = keras.layers.Dense(hp["hidden"], activation="relu")(inp)
        x   = keras.layers.Dropout(hp["dropout"])(x)
        x   = keras.layers.Dense(hp["hidden"]//2, activation="relu")(x)
        out = keras.layers.Dense(1, activation="sigmoid")(x)
        model = keras.Model(inp, out)

        n, p  = (y[tr]==0).sum(), (y[tr]==1).sum() + 1
        cw    = {0: (n+p)/(2*n), 1: (n+p)/(2*p)}

        model.compile(
            optimizer = keras.optimizers.Adam(hp["lr"]),
            loss      = "binary_crossentropy",
            metrics   = [keras.metrics.AUC(name="auc")])

        hist = model.fit(
            X_combined[tr], y[tr],
            validation_data = (X_combined[vl], y[vl]),
            epochs          = n_epochs,
            batch_size      = hp["batch"],
            class_weight    = cw,
            verbose         = 0,
            callbacks       = [keras.callbacks.EarlyStopping(
                monitor="val_auc", patience=3, mode="max",
                restore_best_weights=True)])

        val_auc = max(hist.history.get("val_auc", [0.5]))
        tf.keras.backend.clear_session()
        return float(val_auc)

    except Exception as e:
        print(f"    fitness() error: {e}")
        return 0.5   # neutral, not 0


# =============================================================================
# 1. PSO
# =============================================================================

class PSO:
    def __init__(self, n=10, iters=15, w_max=0.9, w_min=0.4, c1=2.0, c2=2.0):
        self.n=n; self.iters=iters
        self.w_max=w_max; self.w_min=w_min; self.c1=c1; self.c2=c2

    def optimise(self, fit_fn) -> dict:
        print(f"\n{'─'*50}\n  PSO  n={self.n}  iters={self.iters}\n{'─'*50}")
        pos = np.random.uniform(LB, UB, (self.n, DIM))
        vel = np.zeros_like(pos)
        pb  = pos.copy()
        pf  = np.array([fit_fn(p) for p in pos])
        gi  = np.argmax(pf); gp=pb[gi].copy(); gf=pf[gi]
        hist= []

        for it in range(self.iters):
            w = self.w_max - (self.w_max-self.w_min)*it/self.iters
            for i in range(self.n):
                r1,r2 = np.random.rand(DIM), np.random.rand(DIM)
                vel[i]= w*vel[i]+self.c1*r1*(pb[i]-pos[i])+self.c2*r2*(gp-pos[i])
                pos[i]= np.clip(pos[i]+vel[i], LB, UB)
                f=fit_fn(pos[i])
                if f>pf[i]: pf[i]=f; pb[i]=pos[i].copy()
                if f>gf:    gf=f;    gp=pos[i].copy()
            hist.append(gf)
            print(f"  iter {it+1:2d}/{self.iters}  best_AUC={gf:.4f}  mean={pf.mean():.4f}")

        hp=decode(gp); print(f"  ✅ PSO best={gf:.4f}  HP={hp}")
        return {"optimizer":"PSO","best_pos":gp,"best_fit":gf,"best_hp":hp,"history":hist}


# =============================================================================
# 2. GWO
# =============================================================================

class GWO:
    def __init__(self, n=10, iters=15):
        self.n=n; self.iters=iters

    def optimise(self, fit_fn) -> dict:
        print(f"\n{'─'*50}\n  GWO  n={self.n}  iters={self.iters}\n{'─'*50}")
        pos = np.random.uniform(LB, UB, (self.n, DIM))
        fit = np.array([fit_fn(p) for p in pos])
        si  = np.argsort(fit)[::-1]
        ap,af = pos[si[0]].copy(), fit[si[0]]
        bp    = pos[si[1]].copy()
        dp    = pos[si[2]].copy() if len(si)>2 else bp.copy()
        hist  = []

        for it in range(self.iters):
            a = 2 - 2*it/self.iters
            for i in range(self.n):
                new_pos = np.zeros(DIM)
                for ldr in (ap,bp,dp):
                    r1,r2 = np.random.rand(DIM), np.random.rand(DIM)
                    A=2*a*r1-a; C=2*r2
                    new_pos += (ldr - A*np.abs(C*ldr-pos[i]))/3
                pos[i]=np.clip(new_pos,LB,UB)
                f=fit_fn(pos[i]); fit[i]=f
                if f>af: dp=bp.copy(); bp=ap.copy(); ap=pos[i].copy(); af=f
            hist.append(af)
            print(f"  iter {it+1:2d}/{self.iters}  alpha_AUC={af:.4f}")

        hp=decode(ap); print(f"  ✅ GWO best={af:.4f}  HP={hp}")
        return {"optimizer":"GWO","best_pos":ap,"best_fit":af,"best_hp":hp,"history":hist}


# =============================================================================
# 3. HHO
# =============================================================================

class HHO:
    def __init__(self, n=10, iters=15):
        self.n=n; self.iters=iters

    @staticmethod
    def _levy(d=DIM, beta=1.5):
        import math
        num = math.gamma(1+beta)*np.sin(np.pi*beta/2)
        den = math.gamma((1+beta)/2)*beta*(2**((beta-1)/2))
        s   = (num/den)**(1/beta)
        u=np.random.randn(d)*s; v=np.random.randn(d)
        return u/np.abs(v)**(1/beta)

    def optimise(self, fit_fn) -> dict:
        print(f"\n{'─'*50}\n  HHO  n={self.n}  iters={self.iters}\n{'─'*50}")
        pos  = np.random.uniform(LB, UB, (self.n, DIM))
        fit  = np.array([fit_fn(p) for p in pos])
        ri   = np.argmax(fit); rp=pos[ri].copy(); rf=fit[ri]
        loud = np.ones(self.n);  pulse=np.random.rand(self.n)
        hist = []

        for it in range(self.iters):
            E0=2*np.random.rand()-1; E=2*E0*(1-it/self.iters)
            for i in range(self.n):
                q=np.random.rand(); r=np.random.rand(); J=2*(1-r)
                if abs(E)>=1:
                    ri2=np.random.randint(self.n)
                    pos[i]=pos[ri2]-r*np.abs(pos[ri2]-2*r*pos[i])
                elif r>=0.5 and abs(E)>=0.5:
                    pos[i]=rp-E*np.abs(J*rp-pos[i])
                elif r>=0.5 and abs(E)<0.5:
                    pos[i]=rp-E*np.abs(rp-pos[i])
                elif r<0.5 and abs(E)>=0.5:
                    X1=np.clip(rp-E*np.abs(J*rp-pos[i]),LB,UB)
                    pos[i]=X1 if fit_fn(X1)>fit[i] else \
                           rp-E*np.abs(J*rp-pos[i])+np.random.randn(DIM)*self._levy()
                else:
                    pos[i]=rp-E*np.abs(J*rp-pos.mean(0))
                pos[i]=np.clip(pos[i],LB,UB)
                f=fit_fn(pos[i]); fit[i]=f
                if f>rf: rp=pos[i].copy(); rf=f
            hist.append(rf)
            print(f"  iter {it+1:2d}/{self.iters}  rabbit_AUC={rf:.4f}")

        hp=decode(rp); print(f"  ✅ HHO best={rf:.4f}  HP={hp}")
        return {"optimizer":"HHO","best_pos":rp,"best_fit":rf,"best_hp":hp,"history":hist}


# =============================================================================
# 4. BAO
# =============================================================================

class BAO:
    def __init__(self, n=10, iters=15, f_min=0, f_max=2, alpha=0.9, gamma=0.9):
        self.n=n; self.iters=iters
        self.f_min=f_min; self.f_max=f_max
        self.alpha=alpha; self.gamma=gamma

    def optimise(self, fit_fn) -> dict:
        print(f"\n{'─'*50}\n  BAO  n={self.n}  iters={self.iters}\n{'─'*50}")
        pos  = np.random.uniform(LB, UB, (self.n, DIM))
        vel  = np.zeros_like(pos)
        freq = np.zeros(self.n)
        loud = np.ones(self.n); pulse=np.random.rand(self.n)
        fit  = np.array([fit_fn(p) for p in pos])
        bi   = np.argmax(fit); bp=pos[bi].copy(); bf=fit[bi]
        hist = []

        for it in range(self.iters):
            for i in range(self.n):
                freq[i]=self.f_min+(self.f_max-self.f_min)*np.random.rand()
                vel[i] =vel[i]+(pos[i]-bp)*freq[i]
                npos   =np.clip(pos[i]+vel[i],LB,UB)
                if np.random.rand()>pulse[i]:
                    npos=np.clip(bp+0.001*np.random.randn(DIM),LB,UB)
                f=fit_fn(npos)
                if f>fit[i] and np.random.rand()<loud[i]:
                    pos[i]=npos; fit[i]=f
                    loud[i]*=self.alpha
                    pulse[i]=pulse[i]*(1-np.exp(-self.gamma*(it+1)))
                    if f>bf: bp=npos.copy(); bf=f
            hist.append(bf)
            print(f"  iter {it+1:2d}/{self.iters}  best_AUC={bf:.4f}")

        hp=decode(bp); print(f"  ✅ BAO best={bf:.4f}  HP={hp}")
        return {"optimizer":"BAO","best_pos":bp,"best_fit":bf,"best_hp":hp,"history":hist}


# =============================================================================
# 5. RUN ALL
# =============================================================================

def run_all_hpo(fusion_inputs: dict, n_agents=8, n_iters=10,
                 fit_epochs=5, save_dir="data/hpo") -> dict:
    os.makedirs(save_dir, exist_ok=True)

    X_sp = fusion_inputs["X_spatial"]
    X_t  = fusion_inputs["X_temporal"]
    y    = fusion_inputs["y"]

    def fit_fn(pos):
        return fitness(pos, X_sp, X_t, y, n_epochs=fit_epochs)

    opts = {"PSO": PSO(n=n_agents, iters=n_iters),
            "GWO": GWO(n=n_agents, iters=n_iters),
            "HHO": HHO(n=n_agents, iters=n_iters),
            "BAO": BAO(n=n_agents, iters=n_iters)}

    results = {}
    print(f"\n{'='*55}")
    print(f"  HPO: 4 algorithms  agents={n_agents}  iters={n_iters}")
    print(f"  Input shapes: sp={X_sp.shape}  t={X_t.shape}  y={y.shape}")
    print(f"  Pos rate: {y.mean():.2%}")
    print(f"{'='*55}")

    for name, opt in opts.items():
        t0  = time.time()
        res = opt.optimise(fit_fn)
        res["time_s"] = time.time()-t0
        results[name] = res

    # Summary
    print(f"\n{'='*55}\n  HPO COMPARISON\n{'='*55}")
    print(f"  {'Opt':5s}  {'AUC':8s}  {'Time':7s}  {'LR':10s}  {'Drop':7s}  {'Hidden':7s}")
    print(f"  {'─'*55}")
    for n,r in results.items():
        hp=r["best_hp"]
        print(f"  {n:5s}  {r['best_fit']:.4f}   {r['time_s']:6.1f}s  "
              f"{hp['lr']:.2e}  {hp['dropout']:.3f}   {hp['hidden']}")

    best = max(results, key=lambda n: results[n]["best_fit"])
    print(f"\n  🏆 Best: {best}  AUC={results[best]['best_fit']:.4f}")
    print(f"     HP: {results[best]['best_hp']}")

    with open(f"{save_dir}/hpo_all.pkl","wb") as f: pickle.dump(results,f)
    return results


if __name__ == "__main__":
    import sys; sys.path.insert(0,".")
    with open("data1/processed/graph.pkl", "rb") as f: g=pickle.load(f)
    with open("data1/processed/temporal.pkl", "rb") as f: t=pickle.load(f)
    from module5_fusion import prepare_fusion_inputs
    fi=prepare_fusion_inputs({"graph":g,"temporal":t}["graph"],
                               {"graph":g,"temporal":t}["temporal"])
    results=run_all_hpo(fi, n_agents=5, n_iters=5, fit_epochs=3)
    print("\n✅ HPO done.")

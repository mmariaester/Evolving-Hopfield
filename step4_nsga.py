"""
step4_nsga.py.

Same phase-1 rule family and harness as step 3, now multi-objective.  The three
competing objectives (locality is free in the parametric family, so it is not an
active objective here):

    * memory horizon   -> MAXIMISE  (online capacity)
    * gracefulness     -> MAXIMISE  (= minimise the steepest one-step drop in the
                                      retention curve; a cliff is bad)
    * basin size       -> MAXIMISE  (max cue-noise still recalled at a recent age)

Feasibility constraint: recent patterns must actually be recalled
(overlap at age 1 >= 0.9).  Without it the optimiser would discover the
degenerate "graceful because everything is uniformly dead" corner -- a flat
low curve has no cliff but stores nothing.

Like step 3: the whole population is one batched evaluation on the P axis, and
streams are resampled every generation.  Because per-generation fitness is
noisy, the FINAL non-dominated set is re-evaluated on many fresh streams before
plotting -- the displayed front is the robust one.

"""
from __future__ import annotations
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
import hopfield_stream as hs

cfg = hs.SimConfig(N=256); N = cfg.N; THR = 0.95
X_LO = np.array([-4.0, -6.0, -8.0, -2.0])     
X_HI = np.array([ 4.0,  4.0,  4.0,  6.0])

HARNESS = dict(S=5, Q=5, L=130,
               ages=(1, 2, 3, 4, 6, 9, 13, 18, 25, 34, 46, 62),
               cue_flip=0.10, max_sweeps=14)
BASIN = dict(age=2, flips=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5), Q=5, max_sweeps=12)


def decode(X):
    Xt = torch.as_tensor(np.asarray(X), dtype=cfg.dtype, device=cfg.device)
    eta = torch.exp(Xt[:, 0]) / N
    a = torch.nn.functional.softplus(Xt[:, 1])
    b = 0.2 * torch.sigmoid(Xt[:, 2])
    w_max = torch.exp(Xt[:, 3]) / N
    return eta, a, b, w_max


@torch.no_grad()
def measure(X, gen_seed):
    # Batched objectives for a whole population. Returns numpy arrays 

    eta, a, b, w_max = decode(X)
    P = eta.shape[0]
    out = hs.retention_curve(eta, a, b, w_max, cfg, P=P, gen_seed=gen_seed, **HARNESS)
    curve = out["curve_mean"]                              # [P, A]
    hz = hs.continuous_horizon(out["ages"], curve, THR)    # [P]
    drop = hs.gracefulness(out["ages"], curve)["max_drop"] # [P], lower=graceful
    recent = curve[:, 0]                                   # [P]
    basin = hs.basin_size(out["W"], out["stream"], cfg, seed=gen_seed + 3,
                          threshold=THR, **BASIN)["radius"] # [P]
    return (hz.cpu().numpy(), drop.cpu().numpy(),
            basin.cpu().numpy(), recent.cpu().numpy())


class HopfieldFront(Problem):
    def __init__(self):
        super().__init__(n_var=4, n_obj=3, n_ieq_constr=1, xl=X_LO, xu=X_HI)
        self.calls = 0

    def _evaluate(self, X, out, *a, **k):
        self.calls += 1
        hz, drop, basin, recent = measure(X, gen_seed=7000 + self.calls)
        out["F"] = np.column_stack([-hz, drop, -basin])  
        out["G"] = (0.90 - recent).reshape(-1, 1)        


def robust_front(X, n_seeds=4):
    # Average objectives over several fresh streams for the final set
    accs = [measure(X, gen_seed=50000 + 137 * s) for s in range(n_seeds)]
    hz = np.mean([a[0] for a in accs], 0)
    drop = np.mean([a[1] for a in accs], 0)
    basin = np.mean([a[2] for a in accs], 0)
    recent = np.mean([a[3] for a in accs], 0)
    return hz, drop, basin, recent


def main():
    torch.manual_seed(0); np.random.seed(0)
    print(f"device={cfg.device}  N={N}")
    print("running NSGA-II (pop=16, gen=10) ...")
    res = minimize(HopfieldFront(), NSGA2(pop_size=16),
                   ("n_gen", 10), seed=1, verbose=False)

    X = np.atleast_2d(res.X)
    hz, drop, basin, recent = robust_front(X, n_seeds=4)
    feasible = recent >= 0.88
    X, hz, drop, basin = X[feasible], hz[feasible], drop[feasible], basin[feasible]
    order = np.argsort(-hz)
    X, hz, drop, basin = X[order], hz[order], drop[order], basin[order]

    print(f"\nPareto set ({len(hz)} feasible rules), sorted by horizon:")
    print("  horizon  max_drop  basin |   eta      a      b     w_max")
    for i in range(len(hz)):
        e, a, b, w = decode(X[i:i+1])
        print(f"  {hz[i]:6.1f}   {drop[i]:6.2f}   {basin[i]:4.2f} | "
              f"{e.item()*N:5.2f}/N {a.item():5.2f} {b.item():6.3f} "
              f"{w.item()*N:5.1f}/N")

    # reference rules for context
    def ref(eta, a, b, w):
        Xr = np.array([[np.log(eta*N), np.log(np.exp(a)-1) if a > 0 else -6.0,
                        np.log((b/0.2)/(1-b/0.2)) if b > 0 else -8.0, np.log(w*N)]])
        h, d, bs, _ = robust_front(Xr, n_seeds=4)
        return h[0], d[0], bs[0]
    storkey = ref(1/N, 1.0, 0.0, 50/N)
    palimp = ref(1/N, 0.0, 0.0, 4/N)
    print(f"\n  reference Storkey a=1     : horizon={storkey[0]:.1f} "
          f"max_drop={storkey[1]:.2f} basin={storkey[2]:.2f}")
    print(f"  reference palimpsest k=4  : horizon={palimp[0]:.1f} "
          f"max_drop={palimp[1]:.2f} basin={palimp[2]:.2f}")

    np.savez("step4_front.npz",
             X=X, horizon=hz, max_drop=drop, basin=basin)

    # keep non-degenerate points for display (drop barely-feasible edge cases)
    keep = (hz >= 3.0) & (basin >= 0.05)
    Hd, Dd, Bd = hz[keep], drop[keep], basin[keep]

    # ---- figure: two projections of the 3-objective front ---------------- #
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5.4))

    sc1 = axL.scatter(Hd, Dd, c=Bd, s=130, cmap="viridis", vmin=0.18, vmax=0.32,
                      edgecolor="k", linewidth=0.6, zorder=3)
    axL.scatter([storkey[0]], [storkey[1]], marker="s", s=150, color="#2e6fc1",
                edgecolor="k", zorder=4, label="canonical Storkey a=1")
    axL.scatter([palimp[0]], [palimp[1]], marker="^", s=150, color="#c1432e",
                edgecolor="k", zorder=4, label="palimpsest k=4")
    axL.annotate("evolved rules here dominate\nStorkey: more capacity AND\n"
                 "less catastrophic",
                 xy=(41, 0.20), xytext=(20, 0.16), fontsize=8.5,
                 arrowprops=dict(arrowstyle="->", color="#444"))
    cb1 = fig.colorbar(sc1, ax=axL); cb1.set_label("basin size")
    axL.set_xlabel("memory horizon  ->  more capacity")
    axL.set_ylabel("steepest drop  ->  down = more graceful")
    axL.invert_yaxis()
    axL.set_title("horizon  vs  gracefulness")
    axL.grid(alpha=0.25); axL.legend(loc="lower left", fontsize=9)

    sc2 = axR.scatter(Hd, Bd, c=Dd, s=130, cmap="plasma_r",
                      edgecolor="k", linewidth=0.6, zorder=3)
    axR.scatter([storkey[0]], [storkey[2]], marker="s", s=150, color="#2e6fc1",
                edgecolor="k", zorder=4, label="canonical Storkey a=1")
    axR.scatter([palimp[0]], [palimp[2]], marker="^", s=150, color="#c1432e",
                edgecolor="k", zorder=4, label="palimpsest k=4")
    cb2 = fig.colorbar(sc2, ax=axR); cb2.set_label("steepest drop (lower=graceful)")
    axR.set_xlabel("memory horizon  ->  more capacity")
    axR.set_ylabel("basin size  ->  more noise-robust")
    axR.set_title("horizon  vs  basin")
    axR.grid(alpha=0.25); axR.legend(loc="upper right", fontsize=9)

    fig.suptitle("Step 4: NSGA-II Pareto front  (N=256, parametric rule family)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig("step4_pareto.png", dpi=130)
    print("\nsaved figure -> step4_pareto.png")


if __name__ == "__main__":
    main()

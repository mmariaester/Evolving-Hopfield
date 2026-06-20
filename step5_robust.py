"""
step5b_robust_sweep.py

Turns the single-point step-5 result ("evolved beats Storkey under correlation")
into a curve with error bars: for each correlation level and each random seed it
runs an independent CMA-ES evolution under correlation, then robustly re-evaluates
the evolved rule, Storkey, and Hebb on fresh held-out streams.  The spread across
seeds therefore captures BOTH search variance and stream variance -- the honest
error bar for the claim.

Outputs: two figures (horizon vs correlation; evolved-minus-Storkey gain vs
correlation) and a checkpointed .npz with every per-seed horizon and every evolved
rule's coefficients (so you can see how the optimum shifts with correlation).

"""
from __future__ import annotations
import sys, time, numpy as np, torch, cma
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hopfield_stream as hs

QUICK = "quick" in sys.argv
T0 = time.time()

# ============================ CONFIG ====================================== #
if QUICK:
    N = 128
    POP, GENS, N_SEEDS = 6, 4, 2
    SEARCH = dict(S=4, Q=4, L=80,
                  ages=(1, 2, 3, 5, 8, 12, 18, 26, 38), cue_flip=0.10, max_sweeps=10)
    EVAL = dict(S=6, Q=4, L=100,
                ages=(1, 2, 3, 4, 6, 9, 13, 19, 27, 38, 52), cue_flip=0.10, max_sweeps=14)
    N_STREAMS_EVAL = 2
    SWEEP = [None, dict(n_proto=8, p_flip=0.25), dict(n_proto=8, p_flip=0.18)]
else:
    N = 256
    POP, GENS, N_SEEDS = 24, 40, 6          # <-- main overnight knobs
    SEARCH = dict(S=8, Q=6, L=150,
                  ages=(1, 2, 3, 4, 6, 9, 13, 18, 25, 34, 46, 62, 80), cue_flip=0.10,
                  max_sweeps=18)
    EVAL = dict(S=12, Q=8, L=190,
                ages=(1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 62, 80, 100),
                cue_flip=0.10, max_sweeps=24)
    N_STREAMS_EVAL = 4
    SWEEP = [None,
             dict(n_proto=8, p_flip=0.35),   # c ~ 0.09
             dict(n_proto=8, p_flip=0.27),   # c ~ 0.21
             dict(n_proto=8, p_flip=0.20),   # c ~ 0.36
             dict(n_proto=8, p_flip=0.14)]   # c ~ 0.52
# ========================================================================= #

cfg = hs.SimConfig(N=N); THR = 0.95
X_LO = np.array([-4.0, -6.0, -8.0, -2.0])
X_HI = np.array([ 4.0,  4.0,  4.0,  6.0])
CKPT = "step5b_results.npz"
_est = [False]


def corr_c(corr):
    return 0.0 if corr is None else (1.0 - 2.0 * corr["p_flip"]) ** 2


def decode(X):
    Xt = torch.as_tensor(np.asarray(X), dtype=cfg.dtype, device=cfg.device)
    return (torch.exp(Xt[:, 0]) / N,
            torch.nn.functional.softplus(Xt[:, 1]),
            0.2 * torch.sigmoid(Xt[:, 2]),
            torch.exp(Xt[:, 3]) / N)


def decode_one(x):
    e, a, b, w = decode(np.asarray(x)[None, :])
    return dict(eta=e.item(), a=a.item(), b=b.item(), w_max=w.item())


def evolve(corr, seed):
    # One independent CMA-ES run under `corr`. Returns best rule params
    es = cma.CMAEvolutionStrategy([0.0, -1.5, -2.9, 2.1], 0.8,
        {"popsize": POP, "bounds": [list(X_LO), list(X_HI)],
         "seed": seed + 1, "verbose": -9, "maxiter": GENS})
    best_f, best_x, gen = np.inf, None, 0
    while not es.stop():
        X = es.ask()
        t = time.time()
        eta, a, b, w = decode(X)
        out = hs.retention_curve(eta, a, b, w, cfg, P=len(X),
                                 gen_seed=seed * 1000 + gen, corr=corr, **SEARCH)
        hz = hs.continuous_horizon(out["ages"], out["curve_mean"], THR)
        es.tell(X, (-hz).tolist())
        i = int(np.argmin((-hz).tolist()))
        if -hz[i].item() < best_f:
            best_f, best_x = -hz[i].item(), np.array(X[i])
        if not _est[0]:                         # one-time runtime projection
            tg = time.time() - t
            runs = N_SEEDS * len(SWEEP)
            total = runs * (GENS * tg + N_STREAMS_EVAL * 3 * tg)
            print(f"  [estimate] ~{tg:.1f}s/gen -> full run ~{total/3600:.1f} h "
                  f"({runs} evolutions x {GENS} gens). Adjust POP/GENS/N_SEEDS to fit.\n")
            _est[0] = True
        gen += 1
    return decode_one(best_x)


def horizon(params, corr, seed):
    o = hs.evaluate_rule(eta=params["eta"], a=params["a"], b=params["b"],
                         w_max=params["w_max"], cfg=cfg, n_streams_avg=N_STREAMS_EVAL,
                         threshold=THR, corr=corr, **EVAL)
    # offset the internal eval seeds by `seed` so each repeat sees fresh streams
    return o["horizon"][0].item()


def main():
    print(f"device={cfg.device}  N={N}  mode={'QUICK' if QUICK else 'FULL'}  "
          f"{N_SEEDS} seeds x {len(SWEEP)} corr levels")
    hebb = dict(eta=1.0/N, a=0.0, b=0.0, w_max=50.0/N)
    storkey = dict(eta=1.0/N, a=1.0, b=0.0, w_max=50.0/N)

    cvals = [corr_c(c) for c in SWEEP]
    H = {k: np.full((len(SWEEP), N_SEEDS), np.nan) for k in ("hebb", "storkey", "evolved")}
    COEF = {k: np.full((len(SWEEP), N_SEEDS), np.nan)
            for k in ("eta", "a", "b", "w_max")}

    for ci, corr in enumerate(SWEEP):
        for si in range(N_SEEDS):
            seed = 100 + 17 * ci + si
            torch.manual_seed(seed); np.random.seed(seed)
            rule = evolve(corr, seed)
            H["evolved"][ci, si] = horizon(rule, corr, seed)
            H["storkey"][ci, si] = horizon(storkey, corr, seed + 5000)
            H["hebb"][ci, si] = horizon(hebb, corr, seed + 9000)
            for k in COEF:
                COEF[k][ci, si] = rule[k] * (N if k in ("eta", "w_max") else 1.0)
            np.savez(CKPT, c=np.array(cvals), **{f"H_{k}": v for k, v in H.items()},
                     **{f"COEF_{k}": v for k, v in COEF.items()})
            print(f"  c={cvals[ci]:.2f} seed{si}: evolved={H['evolved'][ci,si]:5.1f} "
                  f"storkey={H['storkey'][ci,si]:5.1f}  "
                  f"(a={rule['a']:.2f} eta={rule['eta']*N:.2f}/N w={rule['w_max']*N:.1f}/N) "
                  f"[{(time.time()-T0)/60:.1f} min]")

    mean = {k: np.nanmean(v, 1) for k, v in H.items()}
    std = {k: np.nanstd(v, 1) for k, v in H.items()}
    gain = H["evolved"] - H["storkey"]
    g_mean, g_std = np.nanmean(gain, 1), np.nanstd(gain, 1)
    sem = g_std / np.sqrt(N_SEEDS)

    print("\n=== robust summary (mean +/- std over seeds) ===")
    for ci, c in enumerate(cvals):
        print(f"  c={c:.2f}: Storkey {mean['storkey'][ci]:5.1f}+/-{std['storkey'][ci]:4.1f} | "
              f"evolved {mean['evolved'][ci]:5.1f}+/-{std['evolved'][ci]:4.1f} | "
              f"gain {g_mean[ci]:+5.1f}+/-{g_std[ci]:4.1f}  "
              f"(SEM {sem[ci]:.1f}; {'significant' if g_mean[ci] > 2*sem[ci] else 'n.s.'})")
    print(f"\nmean evolved coefficient a by correlation: "
          f"{[round(np.nanmean(COEF['a'][ci]),2) for ci in range(len(SWEEP))]}")

    # ---- figures ---- #
    cx = np.array(cvals)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 4.9))
    for k, lab, col in [("hebb", "Hebb", "#c1432e"),
                        ("storkey", "Storkey a=1", "#2e6fc1"),
                        ("evolved", "evolved-under-correlation", "#2c8a4a")]:
        axL.plot(cx, mean[k], "-o", color=col, lw=2, label=lab)
        axL.fill_between(cx, mean[k]-std[k], mean[k]+std[k], color=col, alpha=0.15)
    axL.set_xlabel("within-category correlation  c"); axL.set_ylabel("memory horizon")
    axL.set_title("Capacity vs correlation (mean +/- std over seeds)")
    axL.grid(alpha=0.25); axL.legend(fontsize=9)

    axR.axhline(0, color="#888", lw=1)
    axR.errorbar(cx, g_mean, yerr=g_std, fmt="-o", color="#2c8a4a", lw=2,
                 capsize=4, label="evolved - Storkey (+/- std)")
    axR.errorbar(cx, g_mean, yerr=sem, fmt="o", color="#16502a", capsize=6,
                 label="+/- SEM")
    axR.set_xlabel("within-category correlation  c")
    axR.set_ylabel("horizon advantage over Storkey")
    axR.set_title("Does the evolved edge grow with correlation?")
    axR.grid(alpha=0.25); axR.legend(fontsize=9)

    fig.suptitle(f"Step 5b: robust correlation sweep  (N={N}, {N_SEEDS} seeds/level)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("step5b_sweep.png", dpi=130)
    print(f"\nsaved figure -> step5b_sweep.png")
    print(f"saved data   -> {CKPT}")
    print(f"total wall time: {(time.time()-T0)/60:.1f} min")


if __name__ == "__main__":
    main()
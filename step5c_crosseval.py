"""
step5c_crosseval.py

The sweep (step5b) only ever tests each evolved rule on the ensemble it was evolved
for, so it cannot tell "a generally better rule" from "a rule matched to the data
statistics".  This script fills the full cross-evaluation grid:

    evolve a rule at correlation c_i  ->  test it at every correlation c_j

If rules systematically do best on the statistics they were evolved for (the
diagonal dominates each test column), the optimum is ensemble-dependent. 
If one rule (likely the c=0 clip+correction rule) wins
every column, then what we really have is a better general-purpose rule than
canonical Storkey.

Method is held fixed from step 3 onward (CMA-ES, same encoding/bounds/settings):
the nail-down phase varies CONDITIONS, not the optimiser. Streams used for testing
are fresh and disjoint from those used during evolution, so a rule is judged on the
ensemble statistics, not on the specific patterns it was trained on.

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
    LEVELS = [None, dict(n_proto=8, p_flip=0.25), dict(n_proto=8, p_flip=0.18)]
else:
    N = 256
    POP, GENS, N_SEEDS = 24, 40, 10        
    SEARCH = dict(S=8, Q=6, L=150,
                  ages=(1, 2, 3, 4, 6, 9, 13, 18, 25, 34, 46, 62, 80), cue_flip=0.10,
                  max_sweeps=18)
    EVAL = dict(S=12, Q=8, L=190,
                ages=(1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 62, 80, 100),
                cue_flip=0.10, max_sweeps=24)
    N_STREAMS_EVAL = 4
    LEVELS = [None,
              dict(n_proto=8, p_flip=0.27),   # c ~ 0.21
              dict(n_proto=8, p_flip=0.20),   # c ~ 0.36
              dict(n_proto=8, p_flip=0.14)]   # c ~ 0.52
# ========================================================================= #

cfg = hs.SimConfig(N=N); THR = 0.95; L = len(LEVELS)
X_LO = np.array([-4.0, -6.0, -8.0, -2.0]); X_HI = np.array([4.0, 4.0, 4.0, 6.0])
CKPT = "step5c_results.npz"
_est = [False]


def corr_c(c):
    return 0.0 if c is None else round((1.0 - 2.0 * c["p_flip"]) ** 2, 2)


def decode(X):
    Xt = torch.as_tensor(np.asarray(X), dtype=cfg.dtype, device=cfg.device)
    return (torch.exp(Xt[:, 0]) / N, torch.nn.functional.softplus(Xt[:, 1]),
            0.2 * torch.sigmoid(Xt[:, 2]), torch.exp(Xt[:, 3]) / N)


def evolve(corr, seed):
    es = cma.CMAEvolutionStrategy([0.0, -1.5, -2.9, 2.1], 0.8,
        {"popsize": POP, "bounds": [list(X_LO), list(X_HI)],
         "seed": seed + 1, "verbose": -9, "maxiter": GENS})
    best_f, best_x, gen = np.inf, None, 0
    while not es.stop():
        X = es.ask(); t = time.time()
        eta, a, b, w = decode(X)
        out = hs.retention_curve(eta, a, b, w, cfg, P=len(X),
                                 gen_seed=seed * 1000 + gen, corr=corr, **SEARCH)
        hz = hs.continuous_horizon(out["ages"], out["curve_mean"], THR)
        es.tell(X, (-hz).tolist())
        i = int(np.argmin((-hz).tolist()))
        if -hz[i].item() < best_f:
            best_f, best_x = -hz[i].item(), np.array(X[i])
        if not _est[0]:
            tg = time.time() - t
            n_evolutions = L * N_SEEDS
            total = n_evolutions * (GENS * tg + L * N_STREAMS_EVAL * 3 * tg)
            print(f"  [estimate] ~{tg:.1f}s/gen -> full run ~{total/3600:.1f} h "
                  f"({n_evolutions} evolutions, {L}x{L} grid). Tune POP/GENS/N_SEEDS.\n")
            _est[0] = True
        gen += 1
    e, a, b, w = decode(best_x[None, :])
    return dict(eta=e.item(), a=a.item(), b=b.item(), w_max=w.item())


def horizon(rule, corr):
    o = hs.evaluate_rule(eta=rule["eta"], a=rule["a"], b=rule["b"], w_max=rule["w_max"],
                         cfg=cfg, n_streams_avg=N_STREAMS_EVAL, threshold=THR,
                         corr=corr, **EVAL)
    return o["horizon"][0].item()


def main():
    cvals = [corr_c(c) for c in LEVELS]
    print(f"device={cfg.device}  N={N}  mode={'QUICK' if QUICK else 'FULL'}  "
          f"grid {L}x{L}, {N_SEEDS} seeds  (c levels {cvals})")

    # M[train, test, seed] = horizon of a rule evolved at LEVELS[train], tested at LEVELS[test]
    M = np.full((L, L, N_SEEDS), np.nan)
    storkey = dict(eta=1.0/N, a=1.0, b=0.0, w_max=50.0/N)
    stork_row = np.full((L, N_SEEDS), np.nan)

    for ti, corr_tr in enumerate(LEVELS):
        for si in range(N_SEEDS):
            seed = 100 + 31 * ti + si
            torch.manual_seed(seed); np.random.seed(seed)
            rule = evolve(corr_tr, seed)
            for tj, corr_te in enumerate(LEVELS):
                M[ti, tj, si] = horizon(rule, corr_te)
            np.savez(CKPT, c=np.array(cvals), M=M, stork=stork_row)
            print(f"  trained c={cvals[ti]:.2f} seed{si}: "
                  f"row={[round(M[ti,tj,si],1) for tj in range(L)]}  "
                  f"(a={rule['a']:.2f}) [{(time.time()-T0)/60:.1f} min]")
    for tj, corr_te in enumerate(LEVELS):       # Storkey reference per test column
        for si in range(N_SEEDS):
            stork_row[tj, si] = horizon(storkey, corr_te)
    np.savez(CKPT, c=np.array(cvals), M=M, stork=stork_row)

    Mm = np.nanmean(M, axis=2)                  # [train, test]
    Ms = np.nanstd(M, axis=2)
    stork = np.nanmean(stork_row, axis=1)       # [test]

    # diagonal dominance: in each TEST column, is the rule evolved on it the best?
    print("\n=== cross-evaluation (rows=trained-on, cols=tested-on; mean horizon) ===")
    header = "  train\\test " + " ".join(f"c={c:<4.2f}" for c in cvals)
    print(header)
    for ti in range(L):
        print(f"  c={cvals[ti]:<4.2f}    " +
              " ".join(f"{Mm[ti,tj]:6.1f}" for tj in range(L)))
    print("  Storkey     " + " ".join(f"{stork[tj]:6.1f}" for tj in range(L)))

    diag_is_best = [int(np.argmax(Mm[:, j]) == j) for j in range(L)]
    col_adv = [Mm[j, j] - np.max([Mm[i, j] for i in range(L) if i != j]) for j in range(L)]
    print(f"\n  diagonal is column-best in {sum(diag_is_best)}/{L} test ensembles")
    print(f"  diagonal advantage per test column (matched - best-other): "
          f"{[round(x,1) for x in col_adv]}")
    if sum(diag_is_best) >= L - 1 and np.mean(col_adv) > 0:
        verdict = "ENSEMBLE-DEPENDENT: rules do best on the statistics they were evolved for."
    elif np.argmax(Mm.sum(0)) == 0 and np.all(Mm[0] >= Mm.max(0) - Ms.max(0)):
        verdict = "GENERAL-PURPOSE: one rule (evolved on random) wins across ensembles."
    else:
        verdict = "MIXED: neither clean diagonal dominance nor a single dominant rule."
    print("  VERDICT:", verdict)

    # ---- figure: raw grid + column-normalised grid ---- #
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    im = axA.imshow(Mm, cmap="viridis", aspect="auto")
    axA.set_xticks(range(L)); axA.set_xticklabels([f"{c:.2f}" for c in cvals])
    axA.set_yticks(range(L)); axA.set_yticklabels([f"{c:.2f}" for c in cvals])
    axA.set_xlabel("tested on  (c)"); axA.set_ylabel("evolved on  (c)")
    axA.set_title("memory horizon")
    for i in range(L):
        for j in range(L):
            axA.text(j, i, f"{Mm[i,j]:.0f}", ha="center", va="center",
                     color="white" if Mm[i, j] < Mm.max()*0.6 else "black", fontsize=9)
    fig.colorbar(im, ax=axA, fraction=0.046)

    norm = Mm / Mm.max(axis=0, keepdims=True)   # per test column
    im2 = axB.imshow(norm, cmap="magma", aspect="auto", vmin=0.4, vmax=1.0)
    axB.set_xticks(range(L)); axB.set_xticklabels([f"{c:.2f}" for c in cvals])
    axB.set_yticks(range(L)); axB.set_yticklabels([f"{c:.2f}" for c in cvals])
    axB.set_xlabel("tested on  (c)"); axB.set_ylabel("evolved on  (c)")
    axB.set_title("column-normalised  (1.0 = best rule for that ensemble)")
    for i in range(L):
        for j in range(L):
            mark = "*" if np.argmax(Mm[:, j]) == i else ""
            axB.text(j, i, f"{norm[i,j]:.2f}{mark}", ha="center", va="center",
                     color="white" if norm[i, j] < 0.75 else "black", fontsize=9)
    fig.colorbar(im2, ax=axB, fraction=0.046)
    fig.suptitle(f"Step 5c: cross-evaluation (N={N}, {N_SEEDS} seeds)  --  "
                 f"diagonal* = ensemble-matched", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("step5c_crosseval.png", dpi=130)
    print(f"\nsaved figure -> step5c_crosseval.png")
    print(f"saved data   -> {CKPT}")
    print(f"total wall time: {(time.time()-T0)/60:.1f} min")


if __name__ == "__main__":
    main()

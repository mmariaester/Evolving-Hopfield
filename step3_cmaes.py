"""
step3_cmaes.py.

Search the phase-1 rule family
    dW_ij = eta*( xi_i xi_j - a*h_i xi_j - a*h_j xi_i - b*W_ij ),  clip |W|<=w_max
for the coefficients that MAXIMISE memory horizon on streamed random patterns.

Harness-validation logic: a known optimum exists -- the Storkey field
correction (a~1, b~0, no effective clip) reaches horizon ~33-36 at N=256, while
a=0 is plain online Hebb (catastrophic, horizon ~0).  Two runs:

  RUN 1 (all 4 free): eta, a, b, w_max.  Recovers a Sptorkey-CLASS optimum, but
        the literal coefficients need not match: the field correction depends on
        a AND the weight scale (set by eta), so (a,eta) form a degeneracy ridge.
  RUN 2 (gauge fixed eta=1/N): only a, b, w_max free.  With the eta gauge
        pinned, the single correction knob is a, so CMA-ES should recover the
        LITERAL a~1 -- confirming the degeneracy reading of run 1.

Reported horizons are robust re-evaluations (more streams, wider age grid):
the per-generation "best" is optimistic (selection on a lucky stream), so the
final number must be measured on fresh streams.

"""
from __future__ import annotations
import numpy as np, torch, cma
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hopfield_stream as hs

cfg = hs.SimConfig(N=256); N = cfg.N; THRESHOLD = 0.95
SEARCH = dict(S=6, Q=6, L=140,
              ages=(1,2,3,4,6,8,11,15,20,27,36,48,62,80),
              cue_flip=0.10, max_sweeps=18)
PLOT = dict(S=8, Q=8, L=160,
            ages=(1,2,3,4,6,8,11,15,20,27,36,48,62,80,100),
            cue_flip=0.10, max_sweeps=25)


def decode(X, free_eta=True):
    # X: [P,d] CMA coords -> (eta,a,b,w_max) torch [P]. d=4 if free_eta else 3.

    Xt = torch.as_tensor(np.asarray(X), dtype=cfg.dtype, device=cfg.device)
    j = 0
    if free_eta:
        eta = torch.exp(Xt[:, 0]) / N; j = 1
    else:
        eta = torch.full((Xt.shape[0],), 1.0 / N, dtype=cfg.dtype, device=cfg.device)
    a = torch.nn.functional.softplus(Xt[:, j])
    b = 0.2 * torch.sigmoid(Xt[:, j + 1])
    w_max = torch.exp(Xt[:, j + 2]) / N
    return eta, a, b, w_max


def decode_one(x, free_eta=True):
    e, a, b, w = decode(np.asarray(x)[None, :], free_eta)
    return dict(eta=e.item(), a=a.item(), b=b.item(), w_max=w.item())


def run_cmaes(free_eta, x0, maxiter, tag):
    lo = ([-4.0] if free_eta else []) + [-6.0, -8.0, -2.0]
    hi = ([ 4.0] if free_eta else []) + [ 4.0,  4.0,  6.0]
    es = cma.CMAEvolutionStrategy(x0, 0.8,
        {"popsize": 8, "bounds": [lo, hi], "seed": 1, "verbose": -9,
         "maxiter": maxiter})
    best_f, best_x, trace, gen = np.inf, np.array(x0), [], 0
    print(f"\n[{tag}]  gen | best_h  mean_h |  eta     a     b    w_max")
    while not es.stop():
        X = es.ask()
        eta, a, b, w_max = decode(X, free_eta)
        out = hs.retention_curve(eta, a, b, w_max, cfg, P=len(X),
                                 gen_seed=1000 + gen, **SEARCH)
        hz = hs.continuous_horizon(out["ages"], out["curve_mean"], THRESHOLD)
        f = (-hz).tolist()
        es.tell(X, f)
        i = int(np.argmin(f))
        if f[i] < best_f:
            best_f, best_x = f[i], np.array(X[i])
        bd = decode_one(best_x, free_eta)
        trace.append((gen, -best_f, float(hz.mean())))
        print(f"        {gen:3d} | {-best_f:6.1f} {float(hz.mean()):7.1f} | "
              f"{bd['eta']*N:4.2f}/N {bd['a']:4.2f} {bd['b']:5.3f} "
              f"{bd['w_max']*N:4.1f}/N")
        gen += 1
    return decode_one(best_x, free_eta), trace


def eval_named(p, n=3):
    return hs.evaluate_rule(eta=p["eta"], a=p["a"], b=p["b"], w_max=p["w_max"],
                            cfg=cfg, n_streams_avg=n, threshold=THRESHOLD, **PLOT)


def main():
    torch.manual_seed(0); np.random.seed(0)

    # RUN 1: all four free, mediocre start (weak correction + mild clip)
    rec4, tr4 = run_cmaes(True,  [0.0, -1.5, -2.9, 2.1], 12, "4-param")
    # RUN 2: eta gauge fixed = 1/N
    rec3, tr3 = run_cmaes(False, [-1.5, -2.9, 2.1], 10, "3-param eta=1/N")

    print("\nrecovered rules:")
    print(f"  run1 (free eta) : eta={rec4['eta']*N:.2f}/N  a={rec4['a']:.2f}  "
          f"b={rec4['b']:.3f}  w_max={rec4['w_max']*N:.1f}/N   "
          f"[a*eta*N={rec4['a']*rec4['eta']*N:.2f}]")
    print(f"  run2 (eta=1/N)  : eta=1.00/N  a={rec3['a']:.2f}  "
          f"b={rec3['b']:.3f}  w_max={rec3['w_max']*N:.1f}/N")

    print("\nrobust re-evaluation (wider ages, more streams):")
    ev4 = eval_named(rec4)
    ev3 = eval_named(rec3)
    hebb = eval_named(dict(eta=1.0/N, a=0.0, b=0.0, w_max=50.0/N))
    stork = eval_named(dict(eta=1.0/N, a=1.0, b=0.0, w_max=50.0/N))
    def row(t, o): print(f"  {t:<26s} horizon={o['horizon'][0].item():5.1f}  "
                         f"recent={o['curve_mean'][0,0].item():.2f}")
    row("evolved (free eta)", ev4); row("evolved (eta=1/N)", ev3)
    row("plain online Hebb", hebb); row("canonical Storkey a=1", stork)

    h4, h3 = ev4["horizon"][0].item(), ev3["horizon"][0].item()
    hH, hS = hebb["horizon"][0].item(), stork["horizon"][0].item()
    beats = (h4 > hH + 5) and (h3 > hH + 5)
    storkey_class = (h4 >= 0.8 * hS) and (h3 >= 0.8 * hS)
    recovers_a = 0.6 <= rec3["a"] <= 1.4
    print("\n" + "=" * 62)
    print(f"  evolution crushes plain Hebb              : "
          f"{'YES' if beats else 'NO'}  ({h4:.0f},{h3:.0f} vs {hH:.0f})")
    print(f"  reaches Storkey-class capacity (>=0.8x)    : "
          f"{'YES' if storkey_class else 'NO'}  (Storkey={hS:.0f})")
    print(f"  with eta gauge fixed, recovers literal a~1 : "
          f"{'YES' if recovers_a else 'NO'}  (a={rec3['a']:.2f})")
    print("=" * 62)
    print("Verdict:", "HARNESS VALIDATED -- known optimum recovered."
          if (beats and storkey_class and recovers_a)
          else "inspect the failing line above.")

    # figure
    ages = ev4["ages"].cpu().numpy()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.6))
    for tr, lab, c in [(tr4, "run1 free eta", "#2c8a4a"),
                       (tr3, "run2 eta=1/N", "#7a4fb0")]:
        axL.plot([t[0] for t in tr], [t[1] for t in tr], "-o", color=c, lw=2, label=lab)
    axL.set_xlabel("generation"); axL.set_ylabel("memory horizon")
    axL.set_title("CMA-ES convergence"); axL.grid(alpha=0.25); axL.legend(fontsize=9)
    for o, lab, st in [
        (hebb,  "plain online Hebb",     dict(color="#c1432e", marker="o")),
        (stork, "canonical Storkey a=1", dict(color="#2e6fc1", marker="s")),
        (ev4,   f"evolved free-eta (a={rec4['a']:.2f})", dict(color="#2c8a4a", marker="^")),
        (ev3,   f"evolved eta=1/N (a={rec3['a']:.2f})",  dict(color="#7a4fb0", marker="D")),
    ]:
        m = o["curve_mean"][0].cpu().numpy()
        axR.plot(ages, m, lw=2, label=lab, **st)
    axR.axhline(THRESHOLD, color="gray", ls="--", lw=1)
    axR.set_xscale("log"); axR.set_xlabel("pattern age"); axR.set_ylabel("recall overlap")
    axR.set_ylim(-0.05, 1.05); axR.set_title("Evolved rules vs. baselines")
    axR.grid(alpha=0.25, which="both"); axR.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig("step3_cmaes.png", dpi=130)
    print("\nsaved figure -> step3_cmaes.png")


if __name__ == "__main__":
    main()

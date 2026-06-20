"""
step6c_gp_robust.py

step6b ran ONE constrained-GP search. GP is stochastic, so a single run proves
little. This version runs N_RUNS independent searches (each its own RNG seed),
collects the best stabiliser from each, and reports distributions:

  * which mechanism each run converged to (field correction / weight decay /
    saturation / other), classified functionally (nearest reference retention
    curve) -- i.e. "GP found a field correction in k/N runs",
  * GP-best horizon as mean +/- std across runs, vs Storkey/Hebb baselines,
    with a paired test that the GP-vs-Storkey margin exceeds the run-to-run spread.

Same constrained representation as step6b (Hebb fixed at the root, only the
stabiliser evolved) and the same fixed GP operators/settings. Per-run
checkpointing to .npz; runtime estimate after the first run.

Usage:
  python3 step6c_gp_robust.py quick            # demo
  python3 step6c_gp_robust.py                  # full run, random patterns
  python3 step6c_gp_robust.py corr             # full run, CORRELATED patterns
"""
from __future__ import annotations
import sys, time, random, math, operator
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from deap import base, creator, gp, tools
import sympy as sp
import hopfield_stream as hs

QUICK = "quick" in sys.argv
CORRELATED = "corr" in sys.argv
CORR = dict(n_proto=8, p_flip=0.18) if CORRELATED else None
T0 = time.time()

# ============================ CONFIG ====================================== #
if QUICK:
    N = 128; N_RUNS = 2; POP = 24; GENS = 26
    SEARCH = dict(S=4, Q=4, L=70, ages=(1, 2, 3, 5, 8, 12, 18, 26, 38),
                  cue_flip=0.10, max_sweeps=10)
    EVAL = dict(S=6, Q=5, L=110, ages=(1, 2, 3, 4, 6, 9, 13, 19, 27, 38, 52, 70),
                cue_flip=0.10, max_sweeps=18)
else:
    N = 256; N_RUNS = 15; POP = 80; GENS = 45      # <-- main overnight knobs
    SEARCH = dict(S=8, Q=5, L=130, ages=(1, 2, 3, 4, 6, 9, 13, 18, 25, 34, 46, 62, 80),
                  cue_flip=0.10, max_sweeps=16)
    EVAL = dict(S=12, Q=6, L=170,
                ages=(1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 62, 80, 100),
                cue_flip=0.10, max_sweeps=22)
EVAL_SEEDS = [42, 43, 44]
# ========================================================================= #

cfg = hs.SimConfig(N=N); THR = 0.95
CKPT = f"step6c_{'corr' if CORR else 'random'}.npz"
_est = [False]


# --------------------------- primitives ------------------------------------ #
def p_add(x, y): return x + y
def p_sub(x, y): return x - y
def p_mul(x, y): return x * y
def p_neg(x): return -x
def p_tanh(x): return torch.tanh(x) if torch.is_tensor(x) else math.tanh(x)
def p_clip(x): return torch.clamp(x, -1., 1.) if torch.is_tensor(x) else max(-1., min(1., x))

pset = gp.PrimitiveSet("MAIN", 5)
pset.renameArguments(ARG0="xi_i", ARG1="xi_j", ARG2="h_i", ARG3="h_j", ARG4="W")
for f, n, nm in [(p_add, 2, "add"), (p_sub, 2, "sub"), (p_mul, 2, "mul"),
                 (p_neg, 1, "neg"), (p_tanh, 1, "tanh"), (p_clip, 1, "clip")]:
    pset.addPrimitive(f, n, name=nm)
pset.addEphemeralConstant("c", lambda: round(random.uniform(-1.5, 1.5), 3))

creator.create("FitMax", base.Fitness, weights=(1.0,))
creator.create("Indiv", gp.PrimitiveTree, fitness=creator.FitMax)
tb = base.Toolbox()
tb.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
tb.register("individual", tools.initIterate, creator.Indiv, tb.expr)
tb.register("population", tools.initRepeat, list, tb.individual)
tb.register("compile", gp.compile, pset=pset)
tb.register("select", tools.selTournament, tournsize=3)
tb.register("mate", gp.cxOnePoint)
tb.register("expr_mut", gp.genFull, min_=0, max_=2)
tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=pset)
tb.decorate("mate", gp.staticLimit(operator.attrgetter("height"), 7))
tb.decorate("mutate", gp.staticLimit(operator.attrgetter("height"), 7))


# --------------------------- constrained storage --------------------------- #
@torch.no_grad()
def store_constrained(stream, stab_fn):
    S, Ln, _ = stream.shape
    W = torch.zeros(S, N, N, device=cfg.device, dtype=cfg.dtype)
    for mu in range(Ln):
        xi = stream[:, mu, :]
        h = torch.einsum("sij,sj->si", W, xi)
        xi_i, xi_j = xi.unsqueeze(2), xi.unsqueeze(1)
        stab = stab_fn(xi_i, xi_j, h.unsqueeze(2), h.unsqueeze(1), W)
        if not torch.is_tensor(stab):
            stab = torch.full_like(W, float(stab))
        dW = xi_i * xi_j + stab
        dW = torch.nan_to_num(dW, nan=0., posinf=20., neginf=-20.).clamp(-20., 20.) / N
        dW = 0.5 * (dW + dW.transpose(-1, -2))
        W = (W + dW)
        W.diagonal(dim1=-2, dim2=-1).zero_()
        W = W.clamp(-8., 8.)
    return W.unsqueeze(0)


@torch.no_grad()
def curve_of(W, stream, hp, seed):
    S, Ln, _ = stream.shape
    ages = torch.as_tensor(list(hp["ages"]), device=cfg.device, dtype=torch.long)
    A, Q = ages.numel(), hp["Q"]
    targ = stream[:, Ln - ages, :]
    g = torch.Generator(device=cfg.device).manual_seed(seed)
    flip = torch.rand(S, A, Q, N, generator=g, device=cfg.device) < hp["cue_flip"]
    cue = targ.unsqueeze(2) * torch.where(flip, -1., 1.).to(cfg.dtype)
    s0 = cue.unsqueeze(0).reshape(1, S, A * Q, N).contiguous()
    s = hs.recall_async(W, s0, cfg, max_sweeps=hp["max_sweeps"], seed=seed + 5)
    return (s.reshape(1, S, A, Q, N) * targ.view(1, S, A, 1, N)).mean(-1).mean(dim=(1, 3))[0]


def horizon_of(W, stream, hp, seed):
    ages = torch.as_tensor(list(hp["ages"]), device=cfg.device, dtype=torch.long)
    return hs.continuous_horizon(ages, curve_of(W, stream, hp, seed).unsqueeze(0), THR)[0].item()


def make_stream(seed, hp):
    return (hs.make_patterns(hp["S"], hp["L"], N, cfg, seed=seed) if CORR is None
            else hs.make_patterns_correlated(hp["S"], hp["L"], N, cfg, seed=seed, **CORR))


_SEED = [0]
def eval_stab(ind):
    try:
        fn = tb.compile(ind)
        st = make_stream(_SEED[0], SEARCH)
        W = store_constrained(st, fn)
        if not torch.isfinite(W).all():
            return (-1.0,)
        return (horizon_of(W, st, SEARCH, _SEED[0]) - 0.03 * max(0, len(ind) - 6),)
    except Exception:
        return (-1.0,)
tb.register("evaluate", eval_stab)


def to_sympy(ind):
    s = sp.symbols("xi_i xi_j h_i h_j W")
    ns = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
          "neg": lambda a: -a, "tanh": sp.tanh, "clip": sp.Function("clip"),
          "xi_i": s[0], "xi_j": s[1], "h_i": s[2], "h_j": s[3], "W": s[4]}
    try:
        return sp.simplify(sp.expand(eval(str(ind), ns)))
    except Exception:
        return None


# reference rules + their EVAL curves (computed once)
REFS = {"field_correction": dict(eta=1/N, a=1.0, b=0.0, w_max=None),
        "weight_decay":     dict(eta=1/N, a=0.0, b=0.06, w_max=None),
        "saturation":       dict(eta=1/N, a=0.0, b=0.0, w_max=3.0/N)}


def ref_eval():
    curves, hz = {}, {}
    for name, r in REFS.items():
        cs, hs_ = [], []
        for sd in EVAL_SEEDS:
            st = make_stream(sd, EVAL)
            W = hs.store_stream(st, eta=r["eta"], a=r["a"], b=r["b"], w_max=r["w_max"], cfg=cfg, P=1)
            cs.append(curve_of(W, st, EVAL, sd)); hs_.append(horizon_of(W, st, EVAL, sd))
        curves[name] = torch.stack(cs).mean(0); hz[name] = float(np.mean(hs_))
    # Storkey == field_correction; add Hebb horizon for context
    cs = []
    for sd in EVAL_SEEDS:
        st = make_stream(sd, EVAL)
        W = hs.store_stream(st, eta=1/N, a=0.0, b=0.0, w_max=None, cfg=cfg, P=1)
        cs.append(horizon_of(W, st, EVAL, sd))
    hz["hebb"] = float(np.mean(cs))
    return curves, hz


def run_one(run_seed, ref_curves):
    random.seed(run_seed); np.random.seed(run_seed); torch.manual_seed(run_seed)
    pop = tb.population(n=POP)
    for ind, fit in zip(pop, map(tb.evaluate, pop)):
        ind.fitness.values = fit
    hof = tools.HallOfFame(1); hof.update(pop)
    for gen in range(GENS):
        _SEED[0] = run_seed * 1000 + gen
        t = time.time()
        off = [tb.clone(o) for o in tb.select(pop, len(pop))]
        for a, b in zip(off[::2], off[1::2]):
            if random.random() < 0.6:
                tb.mate(a, b); del a.fitness.values, b.fitness.values
        for o in off:
            if random.random() < 0.3:
                tb.mutate(o); del o.fitness.values
        inv = [o for o in off if not o.fitness.valid]
        for ind, fit in zip(inv, map(tb.evaluate, inv)):
            ind.fitness.values = fit
        off[0] = tb.clone(hof[0]); pop = off; hof.update(pop)
        if not _est[0]:
            tg = time.time() - t
            total = N_RUNS * (GENS * tg + 6 * tg)
            print(f"  [estimate] ~{tg:.1f}s/gen -> full run ~{total/3600:.2f} h "
                  f"({N_RUNS} runs x {GENS} gens). Tune N_RUNS/N/POP.\n")
            _est[0] = True
    best = hof[0]
    fn = tb.compile(best)
    cs, hsv = [], []
    for sd in EVAL_SEEDS:
        st = make_stream(sd, EVAL); W = store_constrained(st, fn)
        cs.append(curve_of(W, st, EVAL, sd)); hsv.append(horizon_of(W, st, EVAL, sd))
    gp_curve = torch.stack(cs).mean(0); gp_h = float(np.mean(hsv))
    dists = {nm: float((gp_curve - ref_curves[nm]).pow(2).mean().sqrt()) for nm in REFS}
    mech = min(dists, key=dists.get)
    return dict(horizon=gp_h, mech=mech, expr=str(to_sympy(best)), size=len(best), dists=dists)


def main():
    print(f"device={cfg.device}  N={N}  patterns={'CORRELATED' if CORR else 'random'}  "
          f"mode={'QUICK' if QUICK else 'FULL'}  N_RUNS={N_RUNS}")
    ref_curves, ref_h = ref_eval()
    print("reference horizons: " + "  ".join(f"{k}={v:.1f}" for k, v in ref_h.items()))

    results = []
    for ri in range(N_RUNS):
        r = run_one(100 + ri, ref_curves)
        results.append(r)
        np.savez(CKPT, horizons=np.array([x["horizon"] for x in results]),
                 mechs=np.array([x["mech"] for x in results]),
                 ref_h=np.array([ref_h[k] for k in ("field_correction", "weight_decay",
                                                    "saturation", "hebb")]))
        print(f"  run {ri:2d}: horizon={r['horizon']:5.1f}  mechanism={r['mech']:<16s} "
              f"size={r['size']:2d}  [{(time.time()-T0)/60:.1f} min]")

    gp_h = np.array([x["horizon"] for x in results])
    mechs = [x["mech"] for x in results]
    from collections import Counter
    counts = Counter(mechs)
    storkey = ref_h["field_correction"]
    margin = gp_h - storkey

    print("\n=== mechanism distribution across runs ===")
    for m in REFS:
        print(f"  {m:<18s}: {counts.get(m,0):2d}/{N_RUNS}")
    print("\n=== GP-best horizon (mean +/- std over runs) ===")
    print(f"  GP-best : {gp_h.mean():5.1f} +/- {gp_h.std():.1f}")
    print(f"  Storkey : {storkey:5.1f}   Hebb : {ref_h['hebb']:.1f}")
    print(f"  GP - Storkey margin : {margin.mean():+.1f} +/- {margin.std():.1f}  "
          f"(SEM {margin.std()/np.sqrt(N_RUNS):.2f}; "
          f"{'significant' if margin.mean() > 2*margin.std()/np.sqrt(N_RUNS) else 'n.s.'})")

    # figure
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 4.7))
    order = ["field_correction", "weight_decay", "saturation"]
    axL.bar(range(len(order)), [counts.get(m, 0) for m in order],
            color=["#2e6fc1", "#2c8a4a", "#e0a020"], edgecolor="k")
    axL.set_xticks(range(len(order)))
    axL.set_xticklabels(["field\ncorrection", "weight\ndecay", "saturation"])
    axL.set_ylabel(f"runs (of {N_RUNS})")
    axL.set_title("Which mechanism does GP discover?")
    axL.grid(alpha=0.25, axis="y")

    axR.bar(["Hebb", "Storkey", "GP-best"],
            [ref_h["hebb"], storkey, gp_h.mean()],
            yerr=[0, 0, gp_h.std()], capsize=6,
            color=["#c1432e", "#2e6fc1", "#b05fb0"], edgecolor="k")
    axR.set_ylabel("memory horizon")
    axR.set_title(f"GP-best vs baselines (mean+/-std, {N_RUNS} runs)")
    axR.grid(alpha=0.25, axis="y")
    fig.suptitle(f"Step 6c: multi-seed constrained GP -- "
                 f"{'correlated' if CORR else 'random'} patterns (N={N})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    tag = "corr" if CORR else "random"
    fig.savefig(f"step6c_{tag}.png", dpi=130)
    print(f"\nsaved figure -> step6c_{tag}.png")
    print(f"saved data   -> {CKPT}")
    print(f"total wall time: {(time.time()-T0)/60:.1f} min")


if __name__ == "__main__":
    main()

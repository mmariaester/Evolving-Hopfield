"""
step6b_constrained_gp.py 

Cold-start GP (step6) failed on a DECEPTIVE landscape: every good rule needs the
Hebbian term xi_i*xi_j PLUS a stabiliser, but the Hebb term alone is catastrophic, so
neither building block is individually rewarded.  The standard remedy is to constrain
the representation to embed the known building block.  Here each GP individual is only
the stabiliser subtree, and storage uses

    dW_ij = xi_i*xi_j  +  STABILISER(xi_i, xi_j, h_i, h_j, W_ij)

So every candidate already stores patterns; selection now rewards whatever stabiliser
best controls overload.  The scientific question: which mechanism does GP discover?

    * a field correction      ~ -(h_i*xi_j + h_j*xi_i)   -> Storkey
    * a weight decay          ~ -W                        -> palimpsest
    * a saturation            ~ tanh(W) / clip(W)         -> bounded synapse
    * something else                                      -> novel

The winner is classified both symbolically (simplified expression) and functionally
(which reference rule's retention curve it most resembles -- the robust test).

Usage:
  python3 step6b_constrained_gp.py quick          # demo, random patterns
  python3 step6b_constrained_gp.py                # full run, random patterns
  python3 step6b_constrained_gp.py corr           # full run, CORRELATED patterns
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
cfg = hs.SimConfig(N=128); N = cfg.N; THR = 0.95
T0 = time.time(); BUDGET = 150.0 if QUICK else 220.0

SEARCH = dict(S=4, Q=4, L=70, ages=(1, 2, 3, 5, 8, 12, 18, 26, 38),
              cue_flip=0.10, max_sweeps=10)
EVAL = dict(S=6, Q=5, L=110, ages=(1, 2, 3, 4, 6, 9, 13, 19, 27, 38, 52, 70),
            cue_flip=0.10, max_sweeps=18)
POP = 30 if QUICK else 50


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
        hebb = xi_i * xi_j                          
        stab = stab_fn(xi_i, xi_j, h.unsqueeze(2), h.unsqueeze(1), W)
        if not torch.is_tensor(stab):
            stab = torch.full_like(W, float(stab))
        dW = hebb + stab
        dW = torch.nan_to_num(dW, nan=0., posinf=20., neginf=-20.).clamp(-20., 20.)
        dW = (dW / N)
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
    s = s.reshape(1, S, A, Q, N)
    return (s * targ.view(1, S, A, 1, N)).mean(dim=-1).mean(dim=(1, 3))[0]  # [A]


def horizon_of(W, stream, hp, seed):
    ages = torch.as_tensor(list(hp["ages"]), device=cfg.device, dtype=torch.long)
    return hs.continuous_horizon(ages, curve_of(W, stream, hp, seed).unsqueeze(0), THR)[0].item()


SEED = [100]
def eval_stab(ind):
    try:
        fn = tb.compile(ind)
        st = hs.make_patterns(SEARCH["S"], SEARCH["L"], N, cfg, seed=SEED[0]) if CORR is None \
            else hs.make_patterns_correlated(SEARCH["S"], SEARCH["L"], N, cfg, seed=SEED[0], **CORR)
        W = store_constrained(st, fn)
        if not torch.isfinite(W).all():
            return (-1.0,)
        h = horizon_of(W, st, SEARCH, SEED[0])
        return (h - 0.03 * max(0, len(ind) - 6),)     
    except Exception:
        return (-1.0,)
tb.register("evaluate", eval_stab)


# --------------------------- interpretation -------------------------------- #
def to_sympy(ind):
    xi_i, xi_j, h_i, h_j, W = sp.symbols("xi_i xi_j h_i h_j W")
    ns = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b,
          "mul": lambda a, b: a * b, "neg": lambda a: -a, "tanh": sp.tanh,
          "clip": sp.Function("clip"), "xi_i": xi_i, "xi_j": xi_j,
          "h_i": h_i, "h_j": h_j, "W": W}
    try:
        return sp.simplify(sp.expand(eval(str(ind), ns)))
    except Exception:
        return None


def make_stream(seed):
    return (hs.make_patterns(EVAL["S"], EVAL["L"], N, cfg, seed=seed) if CORR is None
            else hs.make_patterns_correlated(EVAL["S"], EVAL["L"], N, cfg, seed=seed, **CORR))


def ref_curve(rule, seed):
    st = make_stream(seed)
    W = hs.store_stream(st, eta=rule["eta"], a=rule["a"], b=rule["b"],
                        w_max=rule["w_max"], cfg=cfg, P=1)
    return curve_of(W, st, EVAL, seed), horizon_of(W, st, EVAL, seed)


def main():
    random.seed(1); np.random.seed(1); torch.manual_seed(1)
    print(f"device={cfg.device}  N={N}  patterns={'CORRELATED' if CORR else 'random'}  "
          f"mode={'QUICK' if QUICK else 'FULL'}")

    # sanity: stabiliser = -(h_i xi_j + h_j xi_i) must reproduce Storkey
    for tag, s in [("stab=0 (pure Hebb)", "neg(neg(sub(W,W)))"),
                   ("stab=-field (Storkey)", "neg(add(mul(h_i,xi_j),mul(h_j,xi_i)))"),
                   ("stab=-W (palimpsest)", "neg(W)")]:
        fn = tb.compile(creator.Indiv.from_string(s, pset))
        st = make_stream(7); W = store_constrained(st, fn)
        print(f"  sanity {tag:<26s} horizon={horizon_of(W, st, EVAL, 7):.1f}")

    pop = tb.population(n=POP)
    for ind, fit in zip(pop, map(tb.evaluate, pop)):
        ind.fitness.values = fit
    hof = tools.HallOfFame(5); hof.update(pop)
    trace = []; gen = 0
    print(f"\nconstrained GP search (budget {BUDGET:.0f}s):")
    while time.time() - T0 < BUDGET and gen < 60:
        SEED[0] = 200 + gen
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
        trace.append((gen, hof[0].fitness.values[0]))
        if gen % 4 == 0:
            print(f"  gen {gen:2d}  best={hof[0].fitness.values[0]:5.1f}  "
                  f"size={len(hof[0])}  ({time.time()-T0:4.0f}s)")
        gen += 1

    best = hof[0]
    simp = to_sympy(best)
    print(f"\nbest stabiliser (raw):       {str(best)}")
    print(f"best stabiliser (simplified): {simp}")

    # reference rules
    refs = {"Storkey (field corr.)": dict(eta=1/N, a=1.0, b=0.0, w_max=None),
            "palimpsest (W-decay)":  dict(eta=1/N, a=0.0, b=0.06, w_max=None),
            "clipped (saturation)":  dict(eta=1/N, a=0.0, b=0.0, w_max=3.0/N),
            "pure Hebb":             dict(eta=1/N, a=0.0, b=0.0, w_max=None)}
    seeds = [42, 43, 44]
    ref_curves, ref_h = {}, {}
    for name, r in refs.items():
        cs, hsv = zip(*[ref_curve(r, s) for s in seeds])
        ref_curves[name] = torch.stack(cs).mean(0); ref_h[name] = float(np.mean(hsv))

    fn = tb.compile(best)
    gp_cs, gp_hs = [], []
    for s in seeds:
        st = make_stream(s); W = store_constrained(st, fn)
        gp_cs.append(curve_of(W, st, EVAL, s)); gp_hs.append(horizon_of(W, st, EVAL, s))
    gp_curve = torch.stack(gp_cs).mean(0); gp_h = float(np.mean(gp_hs))

    # functional classification: nearest reference curve (excl. Hebb)
    dists = {name: float((gp_curve - ref_curves[name]).pow(2).mean().sqrt())
             for name in refs if name != "pure Hebb"}
    nearest = min(dists, key=dists.get)

    print("\nrobust horizons (N=%d, %s):" % (N, "correlated" if CORR else "random"))
    for name in refs:
        print(f"  {name:<24s} horizon={ref_h[name]:5.1f}")
    print(f"  {'GP-best stabiliser':<24s} horizon={gp_h:5.1f}")
    print("\nfunctional fingerprint (RMS curve distance to each reference):")
    for name, d in sorted(dists.items(), key=lambda kv: kv[1]):
        print(f"  {name:<24s} dist={d:.3f}")
    print(f"\n=> GP discovered a rule functionally closest to: {nearest}")
    sstr = str(simp) if simp is not None else str(best)
    sym = ("field correction" if any(t in sstr for t in
           ("h_i*xi_j", "h_j*xi_i", "xi_j*h_i", "xi_i*h_j")) else
           "saturation (tanh/clip of W)" if ("tanh(W)" in sstr or "clip(W)" in sstr) else
           "weight decay (W term)" if "W" in sstr else "constant/other")
    print(f"=> symbolic structure suggests: {sym}")

    # figure
    ages = np.array(EVAL["ages"])
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axL.plot([t[0] for t in trace], [t[1] for t in trace], "-o", color="#b05fb0", lw=2)
    axL.set_xlabel("generation"); axL.set_ylabel("best fitness (horizon)")
    axL.set_title("Constrained GP convergence"); axL.grid(alpha=0.25)
    axR.plot(ages, gp_curve.cpu().numpy(), "-^", color="#b05fb0", lw=2.5,
             label=f"GP-best (h={gp_h:.0f})", zorder=5)
    for name, col in [("Storkey (field corr.)", "#2e6fc1"),
                      ("palimpsest (W-decay)", "#2c8a4a"),
                      ("clipped (saturation)", "#e0a020"),
                      ("pure Hebb", "#c1432e")]:
        axR.plot(ages, ref_curves[name].cpu().numpy(), "--", color=col, lw=1.6,
                 label=f"{name} (h={ref_h[name]:.0f})")
    axR.axhline(THR, color="gray", ls=":", lw=1)
    axR.set_xscale("log"); axR.set_xlabel("pattern age"); axR.set_ylabel("recall overlap")
    axR.set_ylim(-0.05, 1.05); axR.grid(alpha=0.25, which="both")
    axR.set_title(f"GP-best matches: {nearest}"); axR.legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Step 6b: constrained GP (Hebb fixed) -- "
                 f"{'correlated' if CORR else 'random'} patterns", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    tag = "corr" if CORR else "random"
    fig.savefig(f"step6b_constrained_{tag}.png", dpi=130)
    print(f"\nsaved figure -> step6b_constrained_{tag}.png")


if __name__ == "__main__":
    main()

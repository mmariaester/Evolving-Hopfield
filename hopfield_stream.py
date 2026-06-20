"""
hopfield_stream.py 

A streaming (online) Hopfield simulator that provides everything the later
evolutionary search needs:

  * a parametric, online, local storage rule,
  * a fixed asynchronous sign-update recall,
  * a retention curve,
  * exact scalar metrics derived from it (memory horizon, gracefulness, basin).

Everything is batched on four axes, exactly the axes the brief calls for, so the
same code path becomes the EA fitness function later:

    P = population       
    S = stream seeds      (random orderings to average over -> variance)
    Q = probes per age    (denoise the retention curve)
    A = ages              (how long ago a pattern was stored)

Weights live in  W[P, S, N, N].  Patterns are shared across P (fair comparison
between candidate rules) and DIFFER across S.

The parametric rule (phase-1 family).  On presenting pattern xi^mu, update

    dW_ij = eta * ( xi_i xi_j  -  a*h_i xi_j  -  a*h_j xi_i  -  b*W_ij )

with h = W @ xi^mu the local field on the *current* weights.  Special points:
    a=0, b=0, no clip   -> unbounded online Hebb        (catastrophic forgetting)
    a>0                 -> Storkey-family field correction (higher capacity)
    b>0  or  clip        -> palimpsest / bounded rule     (graceful forgetting)

Only torch is required.  matplotlib is optional (used only to save a figure).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

Tensor = torch.Tensor


# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #
@dataclass
class SimConfig:
    N: int = 256
    zero_diag: bool = True         
    symmetric: bool = True       
                              
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float32


def _as_param(x, P: int, cfg: SimConfig) -> Tensor:
    # Broadcast a scalar or length-P sequence to a [P] tensor on the device.
    t = torch.as_tensor(x, device=cfg.device, dtype=cfg.dtype)
    if t.ndim == 0:
        t = t.expand(P).clone()
    assert t.shape == (P,), f"expected scalar or length-{P}, got {tuple(t.shape)}"
    return t


# --------------------------------------------------------------------------- #
# Pattern stream                                                              #
# --------------------------------------------------------------------------- #
def make_patterns(S: int, L: int, N: int, cfg: SimConfig, seed: int = 0) -> Tensor:
    # Random +/-1 stream, shape [S, L, N].  (Correlated ensemble below.)
    g = torch.Generator(device=cfg.device).manual_seed(seed)
    bits = torch.rand(S, L, N, generator=g, device=cfg.device) < 0.5
    return torch.where(bits, 1.0, -1.0).to(cfg.dtype)


def make_patterns_correlated(S: int, L: int, N: int, cfg: SimConfig,
                             n_proto: int = 8, p_flip: float = 0.18,
                             seed: int = 0) -> Tensor:
    
    # Structured stream: `n_proto` random +/-1 prototypes (categories); each stored
    # pattern is a noisy exemplar of a randomly chosen prototype, every bit flipped
    # independently with probability `p_flip`.  Shape [S, L, N].

    # Two patterns of the SAME prototype have expected overlap (1-2*p_flip)^2;
    # different prototypes ~0.  So `p_flip` is the correlation knob
    # (p_flip=0.18 -> within-category correlation ~0.41) and `n_proto` sets how
    # many exemplars share each category.  This breaks the i.i.d. assumption that
    # all the random-pattern capacity theory rests on.
    
    g = torch.Generator(device=cfg.device).manual_seed(seed)
    proto = torch.where(torch.rand(S, n_proto, N, generator=g, device=cfg.device) < 0.5,
                        1.0, -1.0).to(cfg.dtype)                      # [S, n_proto, N]
    assign = torch.randint(0, n_proto, (S, L), generator=g, device=cfg.device)
    base = proto[torch.arange(S, device=cfg.device)[:, None], assign]  # [S, L, N]
    flip = torch.rand(S, L, N, generator=g, device=cfg.device) < p_flip
    return base * torch.where(flip, -1.0, 1.0).to(cfg.dtype)


# --------------------------------------------------------------------------- #
# Storage: the online, local, parametric rule                                 #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def store_stream(stream: Tensor,
                 eta, a, b, w_max,
                 cfg: SimConfig, P: int = 1) -> Tensor:
    
    # Present `stream` ([S, L, N]) one pattern at a time and return W [P, S, N, N].

    # eta, a, b : scalar or length-P.   w_max : scalar, length-P, or None (no clip).
    
    S, L, N = stream.shape
    assert N == cfg.N
    eta = _as_param(eta, P, cfg).view(P, 1, 1, 1)
    a   = _as_param(a,   P, cfg).view(P, 1, 1, 1)
    b   = _as_param(b,   P, cfg).view(P, 1, 1, 1)
    wm  = None if w_max is None else _as_param(w_max, P, cfg).view(P, 1, 1, 1)

    W = torch.zeros(P, S, N, N, device=cfg.device, dtype=cfg.dtype)

    for mu in range(L):
        xi = stream[:, mu, :]                              # [S, N]
        h  = torch.einsum("psij,sj->psi", W, xi)           # field on current W
        xixj   = torch.einsum("si,sj->sij", xi, xi).unsqueeze(0)   # [1,S,N,N]
        hxi_xj = torch.einsum("psi,sj->psij", h, xi)               # h_i xi_j
        xi_hxj = hxi_xj.transpose(-1, -2)                          # h_j xi_i
        dW = eta * (xixj - a * (hxi_xj + xi_hxj) - b * W)
        W = W + dW
        if cfg.zero_diag:
            W.diagonal(dim1=-2, dim2=-1).zero_()
        if wm is not None:
            W = torch.minimum(torch.maximum(W, -wm), wm)

    if cfg.symmetric:
        W = 0.5 * (W + W.transpose(-1, -2))
        if cfg.zero_diag:
            W.diagonal(dim1=-2, dim2=-1).zero_()
    return W


# --------------------------------------------------------------------------- #
# Recall: FIXED asynchronous sign update                                      #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def recall_async(W: Tensor, s: Tensor, cfg: SimConfig,
                 max_sweeps: int = 50, seed: int = 0) -> Tensor:
    
    # Asynchronous sign dynamics.  W: [P,S,N,N].  s: [P,S,M,N] (M = any probe axis).
 
    # One neuron updated at a time; later neurons in a sweep see already-updated
    # neighbours (true async -> energy descent -> guaranteed fixed point on a
    # symmetric, zero-diagonal W).  sign(0) keeps the current state.
    # Stops early when a whole sweep produces zero flips.
    
    P, S, N, _ = W.shape
    s = s.clone()
    g = torch.Generator(device=cfg.device).manual_seed(seed)

    for _ in range(max_sweeps):
        order = torch.randperm(N, generator=g, device=cfg.device)
        flips = torch.zeros((), device=cfg.device)
        for i in order.tolist():
            Wi = W[:, :, i, :]                              # [P,S,N]
            field = torch.einsum("psj,psmj->psm", Wi, s)   # [P,S,M]
            si = s[:, :, :, i]
            new = torch.where(field > 0, torch.ones_like(si),
                  torch.where(field < 0, -torch.ones_like(si), si))
            flips = flips + (new != si).sum()
            s[:, :, :, i] = new
        if flips.item() == 0:
            break
    return s


# --------------------------------------------------------------------------- #
# Retention curve                                                             #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def retention_curve(eta, a, b, w_max, cfg: SimConfig, *,
                    S: int = 16, L: int = 200,
                    ages: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
                    Q: int = 16, cue_flip: float = 0.10, P: int = 1,
                    max_sweeps: int = 50, gen_seed: int = 0,
                    corr: Optional[dict] = None) -> dict:
    
    # Store a fresh stream, then probe stored patterns by age.

    # Returns a dict with:
    #     ages        : LongTensor [A]                (ascending = most-recent first)
    #     curve_mean  : [P, A]  mean recall overlap vs age
    #     curve_std   : [P, A]  std across stream seeds
    #     overlap     : [P, S, A, Q] raw overlaps
    #     W, stream   : kept for downstream probes 
    
    N = cfg.N
    ages_t = torch.as_tensor(list(ages), device=cfg.device, dtype=torch.long)
    A = ages_t.numel()
    assert int(ages_t.max()) < L, "every age must be < stream length L"

    stream = (make_patterns(S, L, N, cfg, seed=gen_seed) if corr is None
              else make_patterns_correlated(S, L, N, cfg, seed=gen_seed, **corr))
    W = store_stream(stream, eta, a, b, w_max, cfg, P=P)       # [P, S, N, N]

    idx = (L - ages_t)                                         # age 1 -> last stored
    targ = stream[:, idx, :]                                   # [S, A, N]

    # noisy cues: flip a fraction `cue_flip` of bits, independently per probe
    g = torch.Generator(device=cfg.device).manual_seed(gen_seed + 12345)
    flip = torch.rand(S, A, Q, N, generator=g, device=cfg.device) < cue_flip
    signs = torch.where(flip, -1.0, 1.0).to(cfg.dtype)
    cue = targ.unsqueeze(2) * signs                           # [S, A, Q, N]

    s0 = cue.unsqueeze(0).expand(P, S, A, Q, N).reshape(P, S, A * Q, N).contiguous()
    s = recall_async(W, s0, cfg, max_sweeps=max_sweeps, seed=gen_seed + 7)
    s = s.reshape(P, S, A, Q, N)

    overlap = (s * targ.view(1, S, A, 1, N)).mean(dim=-1)      # [P, S, A, Q]
    per_stream = overlap.mean(dim=3)                          # [P, S, A]
    curve_mean = per_stream.mean(dim=1)                       # [P, A]
    curve_std  = per_stream.std(dim=1)                        # [P, A]

    return dict(ages=ages_t, curve_mean=curve_mean, curve_std=curve_std,
                overlap=overlap, W=W, stream=stream)


# --------------------------------------------------------------------------- #
# Exact metrics derived from the curve                                        #
# --------------------------------------------------------------------------- #
def memory_horizon(ages: Tensor, curve: Tensor, threshold: float = 0.95) -> Tensor:
    
    #Largest age whose entire recent prefix stays at/above `threshold`.
    #The online analogue of capacity.  curve: [..., A] aligned to ascending ages.
    #Returns [...]; 0 means even the most recent age fails.
    
    good = (curve >= threshold).to(curve.dtype)
    prefix = torch.cumprod(good, dim=-1)                     
    return (prefix * ages.to(curve.dtype)).max(dim=-1).values


def continuous_horizon(ages: Tensor, curve: Tensor,
                       threshold: float = 0.95) -> Tensor:
    
    # Smooth version of `memory_horizon`: linearly interpolate the age at which
    # the (prefix-minimum) curve crosses `threshold`.  Unlike the integer grid
    # horizon this is a continuous function of the rule parameters, which is what
    # CMA-ES needs to climb.  curve: [..., A] aligned to ascending ages.

    # Three regimes, all continuous at the joins:
    #   * curve never reaches threshold even at age 1 -> sub-threshold partial
    #     credit proportional to age-1 overlap (gives a gradient OUT of the
    #     catastrophic basin, so the optimiser is not stuck on a flat zero),
    #   * curve crosses threshold somewhere in range -> interpolated crossing,
    #   * curve stays above threshold for every probed age -> right-censored at
    #     the oldest age (a lower bound; widen `ages` if rules saturate it).

    ages = ages.to(curve.dtype)
    A = ages.shape[0]
    cmin = torch.cummin(curve, dim=-1).values          
    n_good = (cmin >= threshold).to(torch.long).sum(dim=-1)   

    idx_lo = (n_good - 1).clamp(min=0)
    idx_hi = n_good.clamp(max=A - 1)
    a_lo, a_hi = ages[idx_lo], ages[idx_hi]
    c_lo = torch.gather(cmin, -1, idx_lo.unsqueeze(-1)).squeeze(-1)
    c_hi = torch.gather(cmin, -1, idx_hi.unsqueeze(-1)).squeeze(-1)
    frac = ((c_lo - threshold) / (c_lo - c_hi).clamp(min=1e-6)).clamp(0.0, 1.0)
    interp = a_lo + frac * (a_hi - a_lo)

    full = ages[-1].expand(curve.shape[:-1])
    sub = ages[0] * (curve[..., 0] / threshold).clamp(0.0, 1.0)
    out = torch.where(n_good >= A, full, interp)
    out = torch.where(n_good == 0, sub, out)
    return out


def gracefulness(ages: Tensor, curve: Tensor) -> dict:

    # Shape of the fall-off.  `max_drop` is the steepest one-step decline in the
    # curve (a catastrophic cliff -> large max_drop; a palimpsest -> small).
    # `transition_width` is how many ages the curve spends between 0.9 and 0.1.
    # Both have leading shape [...] from curve [..., A].

    drops = (curve[..., :-1] - curve[..., 1:]).clamp(min=0.0)
    max_drop = drops.max(dim=-1).values if curve.shape[-1] > 1 else torch.zeros(curve.shape[:-1])
    in_band = ((curve <= 0.9) & (curve >= 0.1)).to(curve.dtype).sum(dim=-1)
    return dict(max_drop=max_drop, transition_width=in_band)


@torch.no_grad()
def basin_size(W: Tensor, stream: Tensor, cfg: SimConfig, *, age: int = 1,
               flips: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5),
               Q: int = 16, threshold: float = 0.95,
               max_sweeps: int = 50, seed: int = 0) -> dict:
    
    # At a fixed (recent) age, the largest cue-noise level still recalled.
    # Returns the per-(P,S) overlap at each flip level and the basin radius.
    
    P, S, N, _ = W.shape
    L = stream.shape[1]
    targ = stream[:, L - age, :]                              # [S, N]
    Fl = torch.as_tensor(list(flips), device=cfg.device, dtype=cfg.dtype)
    F = Fl.numel()

    g = torch.Generator(device=cfg.device).manual_seed(seed)
    rnd = torch.rand(S, F, Q, N, generator=g, device=cfg.device)
    flip = rnd < Fl.view(1, F, 1, 1)
    signs = torch.where(flip, -1.0, 1.0).to(cfg.dtype)
    cue = targ.view(S, 1, 1, N) * signs                      # [S, F, Q, N]

    s0 = cue.unsqueeze(0).expand(P, S, F, Q, N).reshape(P, S, F * Q, N).contiguous()
    s = recall_async(W, s0, cfg, max_sweeps=max_sweeps, seed=seed + 1)
    s = s.reshape(P, S, F, Q, N)
    overlap = (s * targ.view(1, S, 1, 1, N)).mean(dim=-1).mean(dim=(1, 3))  # [P, F]

    ok = (overlap >= threshold).to(overlap.dtype)
    radius = (torch.cumprod(ok, dim=-1) * Fl.view(1, F)).max(dim=-1).values  # [P]
    return dict(flips=Fl, overlap=overlap, radius=radius)


# --------------------------------------------------------------------------- #
# Convenience: one call -> scalar objectives (the future EA fitness)          #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_rule(eta, a, b, w_max, cfg: SimConfig, *,
                  n_streams_avg: int = 1, threshold: float = 0.95,
                  **kw) -> dict:

    # Average a rule's retention curve over `n_streams_avg` independent streams
    # (each is itself a batch of S seeds) and return curve + scalar objectives.

    curves, stds = [], []
    last = None
    for r in range(n_streams_avg):
        out = retention_curve(eta, a, b, w_max, cfg, gen_seed=1000 * r, **kw)
        curves.append(out["curve_mean"])
        stds.append(out["curve_std"])
        last = out
    curve = torch.stack(curves).mean(0)                      # [P, A]
    ages = last["ages"]
    hz = memory_horizon(ages, curve, threshold)
    hz_c = continuous_horizon(ages, curve, threshold)
    grace = gracefulness(ages, curve)
    return dict(ages=ages, curve_mean=curve,
                curve_std=torch.stack(stds).mean(0),
                horizon=hz, horizon_c=hz_c, max_drop=grace["max_drop"],
                transition_width=grace["transition_width"],
                W=last["W"], stream=last["stream"])


# --------------------------------------------------------------------------- #
# Rule presets (special points of the family; used as sanity baselines)       #
# --------------------------------------------------------------------------- #
def rule_online_hebb(N: int) -> dict:
    """Unbounded online Hebb -> expected catastrophic forgetting."""
    return dict(eta=1.0 / N, a=0.0, b=0.0, w_max=None)


def rule_storkey_like(N: int) -> dict:
    # Field-corrected (Storkey-family), still unbounded -> high capacity
    return dict(eta=1.0 / N, a=1.0, b=0.0, w_max=None)


def rule_clipped(N: int, clip: Optional[float] = None) -> dict:
    # Bounded synapses -> palimpsest / graceful forgetting.

    # clip and eta are deliberately left as a *starting guess*; calibrating them
    # to the textbook ~0.05N horizon is exactly the job of step 2.

    clip = (3.0 / N ** 0.5) if clip is None else clip
    return dict(eta=1.0 / N ** 0.5, a=0.0, b=0.0, w_max=clip)


# --------------------------------------------------------------------------- #
# Demo                                                                        #
# --------------------------------------------------------------------------- #
def _print_curve(name, ages, curve, std=None):
    print(f"\n{name}")
    print("  age : " + " ".join(f"{int(x):>5d}" for x in ages.tolist()))
    print("  m   : " + " ".join(f"{v:5.2f}" for v in curve.tolist()))
    if std is not None:
        print("  +/- : " + " ".join(f"{v:5.2f}" for v in std.tolist()))


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = SimConfig(N=100)           
    N = cfg.N
    print(f"device={cfg.device}  N={N}")

    ages = (1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50)
    common = dict(S=8, L=80, Q=8, ages=ages, cue_flip=0.10, max_sweeps=40)

    for name, rule in [("unbounded online Hebb", rule_online_hebb(N)),
                       ("Storkey-like (a=1)",     rule_storkey_like(N)),
                       ("clipped / palimpsest",   rule_clipped(N))]:
        out = evaluate_rule(**rule, cfg=cfg, **common)
        _print_curve(name, out["ages"], out["curve_mean"][0], out["curve_std"][0])
        print(f"  -> horizon={out['horizon'][0].item():.0f}  "
              f"max_drop={out['max_drop'][0].item():.2f}  "
              f"transition_width={out['transition_width'][0].item():.0f}")
        basin = basin_size(out["W"], out["stream"], cfg, age=1, Q=8)
        print(f"  -> basin radius (recent, flip frac) = {basin['radius'][0].item():.2f}")

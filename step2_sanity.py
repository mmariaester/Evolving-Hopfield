"""
step2_sanity.py

Goal, straight from the brief:
  (A) reproduce catastophic collapse for unbounded online Hebb, and
  (B) reproduce the ~0.05N graceful horizon for a bounded/clipped rule.

If the harness shows both regimes by hand, it is measuring forgetting correctly
and we can trust it under the evolutionary search.  This script:
  * runs at the real N = 256,
  * calibrates the clipped rule by a small w_max scan (recall is sign-invariant
    to the scale of W, so for the a=0 clipped Hebb only the ratio k = w_max/eta
    matters -- we fix eta = 1/N and scan k = w_max * N),
  * prints a PASS/FAIL table for checks A and B,
  * saves a retention-curve figure.

"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import hopfield_stream as hs


# --------------------------------------------------------------------------- #
cfg = hs.SimConfig(N=256)
N = cfg.N
TARGET = 0.05 * N                    

# A fixed harness, shared by every candidate so comparisons are fair.
# L >> capacity (0.14N ~ 36) so the net is at genuine steady-state overload;
# ages run well past the expected horizon to capture the full fall-off.
HARNESS = dict(
    S=8, Q=8, L=120,
    ages=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 34, 45, 60),
    cue_flip=0.10, max_sweeps=30,
)


def summarize(tag, out):
    c = out["curve_mean"][0]
    h = out["horizon"][0].item()
    print(f"  {tag:<26s} horizon={h:5.1f}  recent(m@age1)={c[0]:.2f}  "
          f"old(m@age{int(out['ages'][-1])})={c[-1]:.2f}  "
          f"max_drop={out['max_drop'][0].item():.2f}")
    return h, c[0].item(), c[-1].item()


def main():
    torch.manual_seed(0)
    print(f"device={cfg.device}  N={N}  target horizon ~0.05N = {TARGET:.1f}\n")

    # --- (A) unbounded online Hebb : expect catastrophic ------------------- #
    print("Baseline A  -- unbounded online Hebb")
    hebb = hs.evaluate_rule(**hs.rule_online_hebb(N), cfg=cfg,
                            n_streams_avg=2, **HARNESS)
    h_hebb, hebb_recent, _ = summarize("online Hebb", hebb)

    # --- reference : Storkey-like (a=1), informational --------------------- #
    print("\nReference   -- Storkey-like field correction (a=1)")
    stork = hs.evaluate_rule(**hs.rule_storkey_like(N), cfg=cfg,
                             n_streams_avg=2, **HARNESS)
    summarize("Storkey-like", stork)

    # --- (B) calibrate a clipped rule to the ~0.05N graceful regime -------- #
    print("\nCalibration -- clipped Hebb (a=0, eta=1/N), scanning k = w_max*N")
    ks = [2, 3, 4, 5, 7, 10]
    scan = []
    for k in ks:
        rule = dict(eta=1.0 / N, a=0.0, b=0.0, w_max=k / N)
        out = hs.evaluate_rule(**rule, cfg=cfg, n_streams_avg=1, **HARNESS)
        h = out["horizon"][0].item()
        recent = out["curve_mean"][0, 0].item()
        old = out["curve_mean"][0, -1].item()
        graceful = (recent >= 0.90) and (old < 0.50)
        scan.append(dict(k=k, h=h, recent=recent, old=old, graceful=graceful))
        print(f"    k={k:<2d}  horizon={h:5.1f}  recent={recent:.2f}  "
              f"old={old:.2f}  graceful={graceful}")

    # pick: graceful first, then horizon closest to 0.05N
    best = max(scan, key=lambda r: (1 if r["graceful"] else 0,
                                    -abs(r["h"] - TARGET)))
    k = best["k"]
    print(f"\n  chosen clipped rule: k = w_max*N = {k}  "
          f"(w_max = {k}/N = {k/N:.4f})")

    clipped = hs.evaluate_rule(eta=1.0 / N, a=0.0, b=0.0, w_max=k / N,
                               cfg=cfg, n_streams_avg=2, **HARNESS)
    h_clip, clip_recent, clip_old = summarize("clipped (chosen)", clipped)

    # --- pass / fail ------------------------------------------------------- #
    check_A = (h_hebb == 0.0) and (hebb["curve_mean"][0].max().item() < 0.70)
    check_B = (clip_recent >= 0.90) and (clip_old < 0.50) and \
              (0.025 * N <= h_clip <= 0.09 * N)

    print("\n" + "=" * 60)
    print("SANITY CHECKS")
    print(f"  (A) catastrophic collapse for unbounded Hebb : "
          f"{'PASS' if check_A else 'FAIL'}")
    print(f"      (horizon=0 and no age recalled; got horizon={h_hebb:.0f}, "
          f"peak overlap={hebb['curve_mean'][0].max().item():.2f})")
    print(f"  (B) graceful ~0.05N horizon for clipped rule : "
          f"{'PASS' if check_B else 'FAIL'}")
    print(f"      (recent recalled, old forgotten, horizon in "
          f"[{0.025*N:.0f}, {0.09*N:.0f}]; got horizon={h_clip:.0f})")
    print("=" * 60)
    print("\nHarness verdict:",
          "TRUSTWORTHY -- both regimes reproduced."
          if (check_A and check_B) else
          "NEEDS WORK -- see failing check above.")

    # --- figure ------------------------------------------------------------ #
    ages = hebb["ages"].cpu().numpy()
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for out, lab, style in [
        (hebb,    "unbounded online Hebb (catastrophic)", dict(color="#c1432e", marker="o")),
        (stork,   "Storkey-like a=1 (reference)",         dict(color="#2e6fc1", marker="s")),
        (clipped, f"clipped k={k} (graceful palimpsest)", dict(color="#2c8a4a", marker="^")),
    ]:
        m = out["curve_mean"][0].cpu().numpy()
        sd = out["curve_std"][0].cpu().numpy()
        ax.plot(ages, m, label=lab, lw=2, **style)
        ax.fill_between(ages, m - sd, m + sd, color=style["color"], alpha=0.12)

    ax.axhline(0.95, color="gray", ls="--", lw=1, label="recall threshold 0.95")
    ax.axvline(TARGET, color="gray", ls=":", lw=1, label=f"0.05N = {TARGET:.0f}")
    ax.set_xscale("log")
    ax.set_xlabel("pattern age  (how many patterns ago it was stored)")
    ax.set_ylabel("recall overlap with target")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(f"Streaming Hopfield retention curves  (N={N}, L={HARNESS['L']})")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    out_png = "step2_retention.png"
    fig.savefig(out_png, dpi=130)
    print(f"\nsaved figure -> {out_png}")


if __name__ == "__main__":
    main()

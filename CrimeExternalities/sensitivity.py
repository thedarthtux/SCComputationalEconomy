"""
Sensitivity analysis: is pricing's advantage over the status quo robust to
parameters we cannot observe?

Three parameters can't be measured from public data, so the script sweeps them
over plausible ranges:
  frustration_k : how strongly each loss raises a victim's weekly quit hazard
                  (how much griefing actually hurts retention)
  grf_share     : griefers as a share of the starting population
  grf_spend     : how much a griefer spends relative to other players
                  (1.0 = same as everyone; 2.0 = whales, the strongest case
                  for tolerating griefing)

For each of the 3 x 3 x 2 = 18 combinations, it runs the status quo and pricing
policies on identical seeds and reports pricing's cumulative revenue gain or
loss in percent.

The grid brackets both sides of the argument. Low frustration_k with
high-spending griefers is the downside case, where griefing barely costs
anything and griefers pay well. High frustration_k with more griefers is the
upside case, where griefing drives churn.
"""
import copy, itertools, json
import numpy as np
from griefing_abm import BASE, run

# --- Parameter grid: 3 x 3 x 2 = 18 scenarios.
#     The middle values (0.005, 0.05) match the BASE calibration, so the
#     central case reproduces the headline run.
grid = dict(frustration_k=[0.002, 0.005, 0.010],   # weak / base / strong churn response to losses
            grf_share=[0.03, 0.05, 0.08],          # griefers: fewer / base / more
            grf_spend=[1.0, 2.0])                  # griefer spend multiple vs other types

runs = 6      # Monte Carlo runs per policy per scenario (18 x 2 x 6 = 216 sims; kept small for speed)
rows = []

# --- Sweep every combination of the grid (Cartesian product).
for fk, gs, sp in itertools.product(*grid.values()):
    prm = copy.deepcopy(BASE)          # fresh copy so scenarios never leak into BASE or each other
    prm["frustration_k"] = fk

    # Rebuild the starting mix for this griefer share. The BASE non-griefer shares
    # (PvE .50, mixed .27, PvP .18, which sum to .95) are rescaled proportionally
    # to fill the remaining 1 - gs, so their relative sizes stay fixed and the
    # mix still sums to 1.
    rest = 1 - gs
    prm["mix0"] = [0.50 / 0.95 * rest, 0.27 / 0.95 * rest, 0.18 / 0.95 * rest, gs]

    # Weekly spend per active player by type [PvE, mixed, PvP, griefer].
    # Non-griefers are fixed at 1.0; only the griefer multiple varies.
    prm["spend"] = [1.0, 1.0, 1.0, sp]

    # --- Run both policies on the same seeds (2000..2005), so the comparison
    #     reflects the policy rather than random noise. Revenue is summed over
    #     the full horizon per run, then averaged across runs.
    #     Seeds differ from monte_carlo()'s 1000+ so this is an independent check.
    rev = {}
    for pol in ["status_quo", "pricing"]:
        rev[pol] = np.mean([sum(run(pol, 2000 + s, prm)["revenue"]) for s in range(runs)])

    # --- Record pricing's cumulative revenue relative to the status quo, in percent
    #     (positive = pricing earns more).
    rows.append(dict(frustration_k=fk, grf_share=gs, grf_spend=sp,
                     pricing_vs_sq_pct=float((rev["pricing"] / rev["status_quo"] - 1) * 100)))
    print(rows[-1], flush=True)        # live progress, one line per scenario

# --- Save the full table for the sensitivity chart, then print the summary.
#     If min > 0, pricing beats the status quo in every scenario tested.
json.dump(rows, open("/home/claude/griefing_abm/sensitivity.json", "w"), indent=1)
d = np.array([r["pricing_vs_sq_pct"] for r in rows])
print("min %.1f  median %.1f  max %.1f" % (d.min(), np.median(d), d.max()))

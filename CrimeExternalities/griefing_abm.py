"""
Griefing as an unpriced externality: an agent-based model of a single-shard MMO.

Illustrative model for the video "Griefing Is Not PvP". It is NOT calibrated to CIG data
(none is public). Parameters are set from public comparators (CIG 2013 survey, Dune:
Awakening, ARC Raiders, EVE) and stated assumptions. The point is the direction and the
asymmetry of outcomes across policy regimes, not the levels.

Player types
  pve     : primarily PvE / industry / exploration / RP
  mixed   : mostly PvE, opts into PvP sometimes
  pvp     : consensual PvP (pirates, bounty hunters, org warfare)
  griefer : kills for its own sake, seeks the softest target

Zones (one shared universe, no lobbies)
  hub  : landing zones, guild halls, mission hubs (where 5.0 concentrates players)
  wild : planetary surfaces, belts, routes
  pvp  : opt-in conflict space (Pyro, contested zones)

Policy regimes
  status_quo : near-zero chance of consequence (Becker p*f ~ 0)
  sorting    : expanded armistice / PvE-flagged hubs, no consequences; griefers relocate
  pricing    : law + reputation: persistent bounties, PvP players paid to hunt griefers
  pricing_buggy : pricing with a high false-positive rate (the early Klescher lesson)
  combined   : sorting + pricing

Weekly steps; Squadron 42 conversion wave arrives at week 20-28.
"""
import json
import numpy as np

TYPES = ["pve", "mixed", "pvp", "griefer"]
PVE, MIX, PVP, GRF = range(4)
ZONES = ["hub", "wild", "pvp"]
HUB, WILD, PZ = range(3)

BASE = dict(
    n0=20000,
    weeks=156,
    mix0=[0.50, 0.27, 0.18, 0.05],          # existing base (2013 survey + comparators)
    mix_new=[0.58, 0.27, 0.12, 0.03],        # S42 converts skew casual
    inflow_base=0.004,                       # weekly organic new players, share of n0
    s42_start=20, s42_len=8, s42_total=0.30, # S42 wave: 30% of n0 over 8 weeks
    zone_pref=[[0.60, 0.40, 0.00],           # pve
               [0.45, 0.40, 0.15],           # mixed
               [0.20, 0.30, 0.50]],          # pvp
    attempts=4.0,                            # griefing attempts per griefer per week
    victim_w=[1.0, 0.7, 0.15],               # pvp players fight back / are not soft
    success=[0.55, 0.45, 0.10],              # attack success by zone (hub, wild, pvp)
    h0=[0.006, 0.006, 0.007, 0.010],         # baseline weekly churn by type
    loss_aversion=2.25,                      # Kahneman-Tversky lambda
    frustration_k=0.005,                     # churn per unit of (lambda * frustration)
    memory=0.7,                              # frustration decay per week
    new_fragility=2.0, new_weeks=8,          # new players quit faster after a loss
    fun_k=0.004,                             # churn reduction per consensual PvP week
    bounty_fun_k=0.002,                      # churn reduction per bounty hunted
    grf_bored_k=0.03,                        # griefer churn when targets dry up
    grf_target=3.0,                          # kills/week a griefer wants
    spend=[1.0, 1.0, 1.0, 1.0],              # weekly spend index per active (neutral)
)

POLICY = {
    "no_griefing":   dict(p=0.03, f=1.0, hub_success_mult=1.0, fp=0.000, attempts_mult=0.0),
    "status_quo":    dict(p=0.03, f=1.0, hub_success_mult=1.0, fp=0.000, attempts_mult=1.0),
    "sorting":       dict(p=0.03, f=1.0, hub_success_mult=0.25, fp=0.000, attempts_mult=1.0),
    "pricing":       dict(p=0.50, f=4.0, hub_success_mult=1.0, fp=0.002, attempts_mult=1.0),
    "pricing_buggy": dict(p=0.50, f=4.0, hub_success_mult=1.0, fp=0.030, attempts_mult=1.0),
    "combined":      dict(p=0.50, f=4.0, hub_success_mult=0.25, fp=0.002, attempts_mult=1.0),
}


# --- State arrays: preallocated to a capacity cap (n0 + expected inflows, +10% headroom).
#     n = number of agents created so far. Agents are never removed; they are
#     only flagged inactive, so typ/cohort keep the full history.

# --- add(): append k agents with types drawn from `mix`, tagged with a cohort
#     (0 = founding population, 1 = organic newcomers, 2 = S42 wave).

# --- Policy levers applied once per run:
#     Sorting:    hub attack success scaled by hub_success_mult (safe-zone protection).
#     Deterrence: deter = exp(-p*f), a smooth Becker proxy. Expected penalty p*f
#                 cuts griefing intensity exponentially
#                 (SQ: p=.03, f=1 -> 0.97; pricing: p=.5, f=4 -> 0.14).

# --- Griefer zone choice: attractiveness = soft-target mass x success rate
#     x exp(-8 * share of all active players who are PvP players in that zone),
#     normalised to probabilities. Griefers seek victims and avoid retaliation.

# --- Consensual PvP: PvP and mixed players in the PvP zone get +1 fun (retention benefit).

# --- Attacks, per zone: griefers in zone z draw Poisson(attempts x attempts_mult
#     x deter x bounty_damp) attempts. Victims are drawn from non-griefers in z,
#     weighted by victim_w (x1.5 if new). Each attempt succeeds with probability
#     succ[z]. Successful attacks add 1 loss to the victim and 1 kill to the attacker.

# --- Enforcement: each successful attack is flagged with probability p.
#     Flagged griefers get bounty = f weeks (bounty damps their intensity to 30%).
#     Up to 3 PvP/mixed hunters per flagged griefer in that zone get bounty fun
#     (scaled so that fun_k * fun = bounty_fun_k per hunt).
#     All bounties then tick down by one week.

# --- Churn hazard: loss aversion multiplies the frustration term (losses hurt about
#     2.25x more than equivalent fun helps). Hazard is clipped to [0, 0.9].

# --- Revenue proxy: sum over active players of type-specific weekly spend.
#     This measures the value of the active stock, not the timing of purchases.


def run(policy, seed, prm=BASE):
     """
    Simulate one weekly path of the player population under a single
    enforcement policy. This is the agent-based core of the model.

    Agents are players of four types (PVE, MIX, PVP, GRF = griefer). Each
    week the simulation does seven things:
      1. Inflows: organic new players (Poisson) plus a time-limited
         Squadron 42 "wave" (deterministic, spread over s42_len weeks).
         Both draw types from the new-player mix, mix_new.
      2. Zone choice: non-griefers pick hub / wild / PvP zone from fixed
         type-specific preferences (zone_pref).
      3. Griefer targeting: griefers choose zones adaptively, weighting
         each zone by its soft-target value, attack success rate and
         (inversely) the density of PvP players who might fight back.
      4. Attacks and enforcement: griefers make Poisson attempts, scaled
         down by Becker-style deterrence exp(-p*f) and by an active
         bounty. Victims are drawn by vulnerability (new players x1.5).
         Each successful kill is flagged with probability p; a flagged
         griefer gets a bounty lasting f weeks. Bounties create "fun"
         (bounty-hunting content) for PvP and mixed players in that zone.
      5. False positives: a buggy law system randomly penalises innocent
         players outside the PvP zone with probability fp.
      6. Churn: each player quits with a weekly hazard of
            h0[type] + frustration_k * loss_aversion * frustration * fragility
                     - fun_k * fun
         Frustration is an exponentially decaying memory of losses.
         Players in their first new_weeks are more fragile.
         Griefers use a separate hazard: they get bored when kills fall
         short of grf_target and are worn down by bounties.
      7. Record active counts by type, the revenue proxy, kills, and
         surviving S42-wave players.

    Args:
        policy: key into POLICY. Sets p (detection probability),
                f (fine size / bounty length), fp (false-positive rate),
                hub_success_mult (sorting) and attempts_mult.
        seed:   RNG seed; the same seed means the same random path.
        prm:    parameter dict (defaults to BASE).

    Returns:
        dict of weekly series: week, active, pve, mixed, pvp, griefer,
        revenue, kills, s42_active, plus the scalar s42_added (total
        players added by the S42 wave).
    """
    rng = np.random.default_rng(seed)
    P = POLICY[policy]
    cap = int(prm["n0"] * (1 + prm["s42_total"] + prm["inflow_base"] * prm["weeks"]) * 1.1)
    typ = np.full(cap, -1)
    active = np.zeros(cap, bool)
    age = np.zeros(cap, int)
    frus = np.zeros(cap)
    cohort = np.zeros(cap, int)            # 0 = existing, 1 = organic new, 2 = S42 wave
    bounty = np.zeros(cap)                 # weeks of bounty remaining (griefers)
    n = 0

    def add(k, mix, coh):
        nonlocal n
        t = rng.choice(4, size=k, p=mix)
        typ[n:n + k] = t
        active[n:n + k] = True
        age[n:n + k] = 0
        cohort[n:n + k] = coh
        n += k

    add(prm["n0"], prm["mix0"], 0)
    h0 = np.array(prm["h0"])
    zpref = np.array(prm["zone_pref"])
    succ = np.array(prm["success"], float)
    succ[HUB] *= P["hub_success_mult"]
    # Becker: deterrence scales griefing intensity by exp(-p*f)
    deter = np.exp(-P["p"] * P["f"])

    out = {k: [] for k in ["week", "active", "pve", "mixed", "pvp", "griefer",
                           "revenue", "kills", "s42_active"]}
    s42_added = 0
    for w in range(prm["weeks"]):
        # inflows
        k = rng.poisson(prm["inflow_base"] * prm["n0"])
        if k:
            add(k, prm["mix_new"], 1)
        if prm["s42_start"] <= w < prm["s42_start"] + prm["s42_len"]:
            k = int(prm["s42_total"] * prm["n0"] / prm["s42_len"])
            add(k, prm["mix_new"], 2)
            s42_added += k

        idx = np.flatnonzero(active[:n])
        t = typ[idx]
        # zone choice for non-griefers
        zone = np.empty(len(idx), int)
        for ty in (PVE, MIX, PVP):
            m = t == ty
            zone[m] = rng.choice(3, size=m.sum(), p=zpref[ty])
        # griefers pick the zone with most soft-target value per unit of danger/penalty
        soft = np.array([np.sum(np.where(zone[t != GRF] == z, np.array(prm["victim_w"])[t[t != GRF]], 0.0))
                         for z in range(3)])
        pvp_density = np.array([np.sum((zone == z) & (t == PVP)) for z in range(3)]) / max(1, len(idx))
        attract = soft * succ * np.exp(-8 * pvp_density)
        gp = attract / attract.sum() if attract.sum() > 0 else np.ones(3) / 3
        gm = t == GRF
        zone[gm] = rng.choice(3, size=gm.sum(), p=gp)

        losses = np.zeros(len(idx))
        kills_by_grf = np.zeros(len(idx))
        fun = np.zeros(len(idx))
        # consensual PvP in pvp zone
        fun[(zone == PZ) & ((t == PVP) | (t == MIX))] += 1.0

        # griefing attacks
        g_idx = np.flatnonzero(gm)
        intensity = deter * np.where(bounty[idx[g_idx]] > 0, 0.3, 1.0)
        vw = np.zeros(len(idx))
        nm = ~gm
        vw[nm] = np.array(prm["victim_w"])[t[nm]]
        newbie = age[idx] < prm["new_weeks"]
        vw[newbie & nm] *= 1.5                      # new players are softer targets
        total_kills = 0
        for z in range(3):
            gz = g_idx[zone[g_idx] == z]
            if len(gz) == 0:
                continue
            cand = np.flatnonzero((zone == z) & nm)
            if len(cand) == 0:
                continue
            att = rng.poisson(prm["attempts"] * P["attempts_mult"] * intensity[np.searchsorted(g_idx, gz)])
            A = att.sum()
            if A == 0:
                continue
            w_ = vw[cand] / vw[cand].sum()
            victims = rng.choice(cand, size=A, p=w_)
            ok = rng.random(A) < succ[z]
            np.add.at(losses, victims[ok], 1.0)
            attacker = np.repeat(gz, att)
            np.add.at(kills_by_grf, attacker[ok], 1.0)
            total_kills += ok.sum()
            # enforcement: each successful attack flagged with prob p -> bounty
            flagged = attacker[ok][rng.random(ok.sum()) < P["p"]]
            if len(flagged):
                bounty[idx[np.unique(flagged)]] = P["f"]
                # bounty hunting = content for pvp/mixed players in the same zone
                hunters = np.flatnonzero((zone == z) & ((t == PVP) | (t == MIX)))
                if len(hunters):
                    h = rng.choice(hunters, size=min(len(hunters), 3 * len(np.unique(flagged))))
                    np.add.at(fun, h, prm["bounty_fun_k"] / prm["fun_k"])
        bounty[idx] = np.maximum(0, bounty[idx] - 1)

        # false positives: innocents caught by a buggy law system
        if P["fp"] > 0:
            fp = nm & (zone != PZ) & (rng.random(len(idx)) < P["fp"])
            losses[fp] += 1.0

        # frustration and churn
        frus[idx] = prm["memory"] * frus[idx] + losses
        frag = np.where(newbie, prm["new_fragility"], 1.0)
        hz = h0[t] + prm["frustration_k"] * prm["loss_aversion"] * frus[idx] * frag - prm["fun_k"] * fun
        # griefers: boredom when kills fall short; bounties wear them down
        gz_all = np.flatnonzero(gm)
        short = np.clip(1 - kills_by_grf[gz_all] / prm["grf_target"], 0, 1)
        hz[gz_all] = h0[GRF] + prm["grf_bored_k"] * short + 0.02 * (bounty[idx[gz_all]] > 0)
        hz = np.clip(hz, 0.0, 0.9)
        quit_ = rng.random(len(idx)) < hz
        active[idx[quit_]] = False
        age[idx] += 1

        a = active[:n]
        out["week"].append(w)
        out["active"].append(int(a.sum()))
        for ty, name in enumerate(TYPES):
            out[name].append(int((a & (typ[:n] == ty)).sum()))
        out["revenue"].append(float(sum(prm["spend"][ty] * (a & (typ[:n] == ty)).sum() for ty in range(4))))
        out["kills"].append(int(total_kills))
        out["s42_active"].append(int((a & (cohort[:n] == 2)).sum()))
    out["s42_added"] = s42_added
    return out


def monte_carlo(runs=40, prm=BASE, policies=None):
    """
    Monte Carlo wrapper: run each policy `runs` times on seeds 1000..1000+runs-1.
    Every policy gets the same seed set (common random numbers), so
    differences between policies reflect the policy, not luck of the draw.

    Per policy it returns:
        active_mean, active_p10, active_p90: weekly active players
                                             (mean and 10-90% band)
        mix_end:   mean end-of-horizon count by player type
        cum_rev:   cumulative revenue per run (array of length runs),
                   used for the 3-year revenue comparisons
        kills_mean: mean weekly griefing kills
        s42_ret26: share of S42-wave players still active 26 weeks
                   after the wave ends, per run
    """
    policies = policies or list(POLICY)
    res = {}
    for pol in policies:
        rs = [run(pol, 1000 + s, prm) for s in range(runs)]
        arr = {k: np.array([r[k] for r in rs]) for k in ["active", "pve", "mixed", "pvp", "griefer",
                                                         "revenue", "kills", "s42_active"]}
        s42_added = np.array([r["s42_added"] for r in rs])
        s42_ret26 = arr["s42_active"][:, BASE["s42_start"] + BASE["s42_len"] + 26 - 1] / s42_added
        res[pol] = dict(
            active_mean=arr["active"].mean(0), active_p10=np.percentile(arr["active"], 10, 0),
            active_p90=np.percentile(arr["active"], 90, 0),
            mix_end={k: float(arr[k][:, -1].mean()) for k in TYPES},
            cum_rev=arr["revenue"].sum(1), kills_mean=arr["kills"].mean(0),
            s42_ret26=s42_ret26,
        )
    return res


if __name__ == "__main__":
    import sys
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    res = monte_carlo(runs)
    base_rev = res["status_quo"]["cum_rev"].mean()
    summary = {}
    for pol, r in res.items():
        summary[pol] = dict(
            active_end=float(r["active_mean"][-1]),
            cum_rev_index=float(r["cum_rev"].mean() / base_rev * 100),
            cum_rev_p10=float(np.percentile(r["cum_rev"], 10) / base_rev * 100),
            cum_rev_p90=float(np.percentile(r["cum_rev"], 90) / base_rev * 100),
            s42_ret26=float(r["s42_ret26"].mean()),
            s42_ret26_p10=float(np.percentile(r["s42_ret26"], 10)),
            s42_ret26_p90=float(np.percentile(r["s42_ret26"], 90)),
            mix_end=r["mix_end"],
            kills_wk52=float(r["kills_mean"][51]),
        )
    print(json.dumps(summary, indent=1))
    np.save("/home/claude/griefing_abm/series.npy",
            {pol: dict(mean=r["active_mean"], p10=r["active_p10"], p90=r["active_p90"]) for pol, r in res.items()},
            allow_pickle=True)

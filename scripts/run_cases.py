"""Run every case study of the paper and store the reduced results.

Usage (Linux, macOS or Windows):
    python scripts/run_cases.py            # all cases, uses all CPU cores
    python scripts/run_cases.py --quick    # coarse version for a smoke test

Outputs: results/cases.pkl (time series) and results/summary.json (scalar metrics).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from tetherscale import (Orbit, Table, TetherSystem, axial_damping_for_ratio,  # noqa: E402
                         circular_section, design_model, homogeneous_tether, pi_groups,
                         rms_deviation, simulate, straight_state)

# ----------------------------------------------------------------------------- prototype
ORBIT = Orbit.circular(400e3)
W_P = ORBIT.Omega
E_DYNEEMA, RHO_DYNEEMA = 110e9, 975.0


def prototype():
    p = homogeneous_tether(L=20e3, n_seg=10, E=E_DYNEEMA, rho=RHO_DYNEEMA, d=1e-3,
                           m_A=500.0, m_B=50.0)
    return p.with_(CA=axial_damping_for_ratio(p, 0.02))


PROTO = prototype()
PI_P = pi_groups(PROTO, W_P)

# bench model: L = 6 m, omega = 0.5 rad/s, end mass B = 1 kg (air puck), bead-loaded tether
L_B, W_B, M_B_BENCH = 6.0, 0.5, 1.0
LAM_B = M_B_BENCH / (PI_P["Pi_mB"] * L_B)
E_STEEL = 200e9


def bench_tether(L=L_B, W=W_B, distort=None):
    lam = M_B_BENCH / (PI_P["Pi_mB"] * L)
    return design_model(PROTO, W_P, L_m=L, W_m=W, lam_m=lam, distort=distort)


def short_orbit_tether(L):
    """Prototype line (same material, diameter and n_seg) shortened to L on the same orbit.

    The material damping is a property of the line, so Pi_c = C_A Omega / EA is unchanged,
    while Pi_e and Pi_b grow as (L_p/L)^2 and (L_p/L)^4.
    """
    s = L / PROTO.L
    return PROTO.with_(L=L, m_A=PROTO.m_A * s, m_B=PROTO.m_B * s)


def steel_bending_distortion(tet, W):
    """Pi_b distortion when the bench tether is a steel wire carrying the required EA."""
    A = tet.EA / E_STEEL
    d = math.sqrt(4 * A / math.pi)
    EI = E_STEEL * circular_section(d)[1]
    return (EI / (tet.lam * W**2 * tet.L**4)) / PI_P["Pi_b"], d


# ----------------------------------------------------------------------------- job runner
IC_TAUT = dict(theta0=math.radians(20.0))
VEPS = 1e-3  # friction regularisation velocity, in units of (omega L)
IC_SLACK = {  # chord shortened, bowed shape and inward elongation rate (in units of the rate W)
    "mild": dict(theta0=math.radians(10.0), stretch=0.97, bow=0.05, radial_rate=-0.5),
    "severe": dict(theta0=math.radians(10.0), stretch=0.90, bow=0.10, radial_rate=-1.0),
}


def run_job(spec):
    name, tet, env, ic, n_orbits, rtol = spec
    sysm = TetherSystem(tet, env)
    ic = dict(ic)
    if "radial_rate" in ic:  # given in units of the reference rate
        ic["radial_rate"] = ic["radial_rate"] * sysm.rate
    y0 = straight_state(sysm, **ic)
    r = simulate(sysm, y0, n_orbits=n_orbits, n_out=int(400 * n_orbits) + 1, rtol=rtol)
    T = r.nd_tension()
    W = sysm.rate
    groups = pi_groups(tet, W, env if isinstance(env, Table) else None)
    return name, dict(
        tau=r.tau, theta=r.libration(), D=r.nd_end_distance(), T=T,
        wall=r.wall, success=bool(r.success), groups=groups,
        env=type(env).__name__, mu=getattr(env, "mu", 0.0), W=W, L=tet.L,
    )


def build_jobs(quick=False):
    no = 1.0 if quick else 3.0
    ns = 1.0 if quick else 2.0
    rt = 1e-8 if quick else 1e-9
    jobs = []
    O = lambda W: Orbit(W)  # noqa: E731

    # A - complete similarity (orbit to orbit)
    jobs.append(("A_proto", PROTO, ORBIT, IC_TAUT, no, rt))
    for tag, Lm, Wm in [("A_2km", 2e3, W_P), ("A_200m", 200.0, W_P), ("A_6m", L_B, W_B)]:
        lam = PROTO.lam * (Lm / PROTO.L) if Wm == W_P else LAM_B
        jobs.append((tag, design_model(PROTO, W_P, Lm, Wm, lam), O(Wm), IC_TAUT, no, rt))

    # B - axial stiffness distortion
    for f in [1e-3, 1e-2, 1e-1, 10.0, 1e2, 1e3]:
        jobs.append((f"B_Pie_{f:g}", bench_tether(distort={"Pi_e": f}), O(W_B), IC_TAUT, no, rt))

    # C - bending (diameter) distortion, taut and slack
    fb_steel, _ = steel_bending_distortion(bench_tether(), W_B)
    fbs = [1e2, 1e4, 1e6, fb_steel, 1e8]
    for lvl, ic in IC_SLACK.items():
        jobs.append((f"C_{lvl}_ref", bench_tether(), O(W_B), ic, ns, rt))
    for f in fbs:
        jobs.append((f"C_taut_{f:.3g}", bench_tether(distort={"Pi_b": f}), O(W_B), IC_TAUT, no, rt))
        for lvl, ic in IC_SLACK.items():
            jobs.append((f"C_{lvl}_{f:.3g}", bench_tether(distort={"Pi_b": f}), O(W_B), ic, ns, rt))

    # E - short tethers of the prototype material on the prototype orbit (in-orbit scaled
    #     demonstrator): same Dyneema line, end masses scaled to keep Pi_mA, Pi_mB
    for tag, Lm in [("2km", 2e3), ("630m", 2e4 / 1e3 ** 0.5)]:
        te = short_orbit_tether(Lm)
        jobs.append((f"E_{tag}_taut", te, ORBIT, IC_TAUT, no, rt))
        # the 630 m slack case stalls at rtol = 1e-9 (Radau steps collapse at the snaps);
        # at 1e-7 it runs, and the 2 km case gives the same metrics at both tolerances
        jobs.append((f"E_{tag}_mild", te, ORBIT, IC_SLACK["mild"], ns, rt if tag == "2km" else 1e-7))

    # D - rotating testbed
    tb = bench_tether()
    jobs.append(("D_flat", tb, Table.flat(W_B), IC_TAUT, no, rt))
    jobs.append(("D_saddle_steel", bench_tether(distort={"Pi_b": fb_steel}),
                 Table.saddle(W_B, mu=1e-4, v_eps=VEPS * W_B * L_B), IC_TAUT, no, rt))
    omegas = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0] if not quick else [0.2, 0.5]
    pfs = [0.0, 1e-3, 1e-2, 3e-2, 1e-1] if not quick else [0.0, 1e-2]
    for w in omegas:
        tw = bench_tether(W=w)
        jobs.append((f"D_orbit_w{w:g}", tw, O(w), IC_TAUT, no, rt))
        for pf in pfs:
            mu = pf * w**2 * L_B / 9.80665
            jobs.append((f"D_saddle_w{w:g}_pf{pf:g}", tw,
                         Table.saddle(w, mu=mu, v_eps=VEPS * w * L_B), IC_TAUT, no, rt))
    return jobs, fb_steel


# ----------------------------------------------------------------------------- metrics
def lib_freq(tau, theta):
    th = theta - np.mean(theta)
    zc = np.where(np.diff(np.sign(th)) != 0)[0]
    if len(zc) < 3:
        return float("nan")
    # linear interpolation of the crossing instants
    tz = tau[zc] - th[zc] * (tau[zc + 1] - tau[zc]) / (th[zc + 1] - th[zc])
    return float(np.pi / np.mean(np.diff(tz)))


def summarise(res, fb_steel):
    S = {"prototype": {k: float(v) for k, v in PI_P.items()},
         "orbit_rate_LEO": W_P, "bench": {}, "A": {}, "B": {}, "C_taut": {}, "C_mild": {},
         "C_severe": {},
         "D": {}, "fb_steel": fb_steel}
    tb = bench_tether()
    S["bench"] = {"L": L_B, "omega": W_B, "lam": tb.lam, "EA": tb.EA, "m_A": tb.m_A,
                  "m_B": tb.m_B, "steel_wire_d": steel_bending_distortion(tb, W_B)[1],
                  "Pi_s": W_B**2 * L_B / 9.80665,
                  "specific_modulus_A_2km": (2e3 / 20e3) ** 2 * E_DYNEEMA / RHO_DYNEEMA,
                  "specific_modulus_A_200m": (200 / 20e3) ** 2 * E_DYNEEMA / RHO_DYNEEMA}
    ref = res["A_proto"]

    def err(a, b, key="theta"):
        return rms_deviation(a[key], b[key], b[key])

    for k in [k for k in res if k.startswith("A_") and k != "A_proto"]:
        r = res[k]
        S["A"][k] = {"e_theta": err(r, ref), "e_T": rms_deviation(r["T"], ref["T"], ref["T"]),
                     "wall": r["wall"]}
    S["A"]["A_proto"] = {"wall": ref["wall"], "freq": lib_freq(ref["tau"], ref["theta"])}
    base = res["A_6m"]
    for k in [k for k in res if k.startswith("B_")]:
        r = res[k]
        S["B"][k] = {"e_theta": err(r, base), "e_T": rms_deviation(r["T"], base["T"], base["T"]),
                     "wall": r["wall"], "wall_ref": base["wall"]}
    for k in [k for k in res if k.startswith("C_taut_")]:
        S["C_taut"][k] = {"e_theta": err(res[k], base),
                          "e_T": rms_deviation(res[k]["T"], base["T"], base["T"])}
    S["E"] = {}
    for k in [k for k in res if k.startswith("E_")]:
        r = res[k]
        b = ref if k.endswith("_taut") else res["C_mild_ref"]
        S["E"][k] = {"L": r["L"], "Pi_e_ratio": r["groups"]["Pi_e"] / PI_P["Pi_e"],
                     "Pi_b_ratio": r["groups"]["Pi_b"] / PI_P["Pi_b"],
                     "Pi_c_ratio": r["groups"]["Pi_c"] / PI_P["Pi_c"],
                     "e_theta": err(r, b), "e_D": err(r, b, "D"),
                     "e_T": rms_deviation(r["T"], b["T"], b["T"]),
                     "Tmax_ratio": float(r["T"].max() / b["T"].max()),
                     "freq": lib_freq(r["tau"], r["theta"]),
                     "slack_fraction": float((r["T"].min(axis=1) <= 0).mean()),
                     "wall": r["wall"]}
    for lvl in IC_SLACK:
        sref = res[f"C_{lvl}_ref"]
        S[f"C_{lvl}"]["slack_fraction_ref"] = float((sref["T"].min(axis=1) <= 0).mean())
        for k in [k for k in res if k.startswith(f"C_{lvl}_") and k != f"C_{lvl}_ref"]:
            r = res[k]
            S[f"C_{lvl}"][k] = {"factor": float(k.rsplit("_", 1)[1]),
                                "e_theta": err(r, sref), "e_D": err(r, sref, "D"),
                                "e_T": rms_deviation(r["T"], sref["T"], sref["T"]),
                                "Tmax_ratio": float(r["T"].max() / sref["T"].max())}
    for k in [k for k in res if k.startswith("D_saddle_w")]:
        w = float(k.split("_w")[1].split("_pf")[0])
        o = res[f"D_orbit_w{w:g}"]
        r = res[k]
        mu = r["mu"]
        S["D"][k] = {"omega": w, "mu": mu, "Pi_s": w**2 * L_B / 9.80665,
                     "Pi_f": mu * 9.80665 / (w**2 * L_B), "e_theta": err(r, o),
                     "freq_ratio": lib_freq(r["tau"], r["theta"]) / lib_freq(o["tau"], o["theta"]),
                     "e_T": rms_deviation(r["T"], o["T"], o["T"]), "wall": r["wall"]}
    o5 = res[f"D_orbit_w{W_B:g}"]
    for k in ["D_flat", "D_saddle_steel"]:
        S["D"][k] = {"e_theta": err(res[k], o5),
                     "theta_ptp_deg": float(np.degrees(np.ptp(res[k]["theta"])))}
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--fresh", action="store_true", help="ignore cached job results")
    ap.add_argument("--only", default=None,
                    help="regular expression; run only the uncached jobs whose name matches")
    ap.add_argument("--cached-only", action="store_true",
                    help="summarise the cached jobs only; missing jobs are reported, not run")
    args = ap.parse_args()
    jobs, fb_steel = build_jobs(args.quick)
    print(f"{len(jobs)} jobs on {args.procs} processes")
    t0 = time.perf_counter()
    cache = os.path.join(ROOT, "results", "cache" + ("_quick" if args.quick else ""))
    os.makedirs(cache, exist_ok=True)
    res = {}
    todo = []
    for j in jobs:
        f = os.path.join(cache, j[0] + ".pkl")
        if os.path.exists(f) and not args.fresh:
            with open(f, "rb") as fh:
                res[j[0]] = pickle.load(fh)
        else:
            todo.append(j)
    print(f"{len(res)} cached, {len(todo)} to run")
    if args.only:
        import re
        skipped = [j[0] for j in todo if not re.search(args.only, j[0])]
        todo = [j for j in todo if re.search(args.only, j[0])]
        if skipped:
            print("not run (--only): " + ", ".join(skipped))
    if args.cached_only and todo:
        print("not run (--cached-only): " + ", ".join(j[0] for j in todo))
        todo = []
    with mp.Pool(args.procs) as pool:
        for name, out in pool.imap_unordered(run_job, todo):
            res[name] = out
            with open(os.path.join(cache, name + ".pkl"), "wb") as fh:
                pickle.dump(out, fh)
            print(f"  {name:28s} {out['wall']:7.1f} s  ok={out['success']}", flush=True)
    with open(os.path.join(ROOT, "results", "cases.pkl"), "wb") as fh:
        pickle.dump(res, fh)
    S = summarise(res, fb_steel)
    S["not_computed"] = sorted(j[0] for j in jobs if j[0] not in res)
    with open(os.path.join(ROOT, "results", "summary.json"), "w") as fh:
        json.dump(S, fh, indent=1)
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()

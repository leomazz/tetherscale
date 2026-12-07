"""Manoeuvre cases: deployment, retrieval and capture, in orbit and on the saddle testbed.

Usage:
    python scripts/run_manoeuvres.py [--procs N] [--fresh]

Every case is compared with the 20 km prototype in the Hill frame of the 400 km orbit.
The reel law and the capture data are given in dimensionless form, so the bench models
reproduce them with the scale factors of the bench (time 1/omega, velocity omega L).

Outputs: results/manoeuvres.pkl (time series) and results/summary_manoeuvres.json.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from run_cases import (E_STEEL, L_B, ORBIT, PROTO, VEPS, W_B, W_P,  # noqa: E402
                       bench_tether)
from tetherscale import (Orbit, Reel, Table, TetherSystem, capture, pi_groups,  # noqa: E402
                         rms_deviation, simulate, simulate_events, straight_state)

RHO_STEEL = 7850.0
TWO_PI = 2.0 * math.pi

# dimensionless manoeuvre data -----------------------------------------------------------
REELS = {"dep": Reel(0.25, 1.0, 0.0, TWO_PI),   # pay out from L/4 to L in one orbit
         "ret": Reel(1.0, 0.25, 0.0, TWO_PI)}   # reel in from L to L/4 in one orbit
N_ORB_REEL = 2.0
HOOK_FRAC = 0.1                     # end body B before capture: 10 % of the final m_B
U_CAPTURE = np.array([0.10, 0.25])  # payload velocity relative to B, in units of (W L)
TAU_CAPTURE = 3.2                   # about half an orbit after release (not on an output sample)
N_ORB_CAPT = 2.5


def bench(W=W_B):
    return bench_tether(W=W)


BENCH = bench()
LAM_BENCH = BENCH.lam


def bare_wire(tet):
    """Bench line without beads: the steel wire that carries EA sets the linear density."""
    A = tet.EA / E_STEEL
    return tet.with_(lam=RHO_STEEL * A)


def saddle(W, Pi_f=0.0):
    mu = Pi_f * W**2 * L_B / 9.80665
    return Table.saddle(W, mu=mu, v_eps=VEPS * W * L_B)


def hook_version(tet):
    return tet.with_(m_B=HOOK_FRAC * tet.m_B)


def build_jobs():
    envs = [("proto", PROTO, ORBIT),
            ("hill", BENCH, Orbit(W_B)),                        # bench line, exact field
            ("saddle_w0.5", BENCH, saddle(0.5)),
            ("saddle_w0.25", bench(0.25), saddle(0.25)),
            ("saddle_w0.25_pf0.01", bench(0.25), saddle(0.25, 0.01)),
            ("bare_hill", bare_wire(BENCH), Orbit(W_B))]       # beads removed
    jobs = []
    for kind in ("dep", "ret"):
        for tag, tet, env in envs:
            jobs.append((f"{kind}_{tag}", kind, tet, env))
    for tag, tet, env in envs[:5]:
        jobs.append((f"cap_{tag}", "cap", tet, env))
    return jobs


def run_job(spec):
    name, kind, tet, env = spec
    if kind in REELS:
        s = TetherSystem(tet, env, REELS[kind])
        r = simulate(s, straight_state(s), n_orbits=N_ORB_REEL,
                     n_out=int(400 * N_ORB_REEL) + 1)
        ell = np.array([REELS[kind](tau)[0] for tau in r.tau])
    else:
        full = tet
        s = TetherSystem(hook_version(tet), env)
        m_P = full.m_B - s.tether.m_B
        u = U_CAPTURE * s.rate * tet.L

        def ev(sysm, y):
            return capture(sysm, y, m_P, u)
        r = simulate_events(s, straight_state(s), N_ORB_CAPT, [(TAU_CAPTURE, ev)],
                            n_out=int(400 * N_ORB_CAPT) + 1)
        ell = np.ones_like(r.t)
    return name, dict(tau=r.tau, theta=r.libration(), D=r.nd_end_distance(),
                      T=r.nd_tension(), ell=ell, wall=r.wall, success=bool(r.success),
                      W=s.rate, L=tet.L, env=type(env).__name__,
                      groups=pi_groups(tet, s.rate, env if isinstance(env, Table) else None))


def summarise(res):
    S = {}
    for name, r in res.items():
        kind = name.split("_")[0]
        ref = res.get(f"{kind}_proto")
        if ref is None or name == f"{kind}_proto" or len(r["tau"]) != len(ref["tau"]):
            continue
        S[name] = {
            "e_theta": rms_deviation(r["theta"], ref["theta"], ref["theta"]),
            "e_D": rms_deviation(r["D"], ref["D"], ref["D"]),
            # tension in units of m_B W^2 L, so that a model with another line density
            # (bare wire) is compared on the force carried to end body B
            "e_T": rms_deviation(r["T"] / r["groups"]["Pi_mB"], ref["T"] / ref["groups"]["Pi_mB"],
                                 ref["T"] / ref["groups"]["Pi_mB"]),
            "theta_range_deg": [float(np.degrees(r["theta"].min())),
                                float(np.degrees(r["theta"].max()))],
            "Tmax_ratio": float((r["T"].max() / r["groups"]["Pi_mB"])
                                / (ref["T"].max() / ref["groups"]["Pi_mB"])),
            "max_dtheta_deg": float(np.degrees(np.abs(r["theta"] - ref["theta"]).max())),
            "Pi_s": r["groups"].get("Pi_s"), "Pi_f": r["groups"].get("Pi_f"),
            "Pi_e": r["groups"]["Pi_e"], "Pi_mB": r["groups"]["Pi_mB"],
            "wall": r["wall"], "success": r["success"]}
    for kind in ("dep", "ret", "cap"):
        ref = res.get(f"{kind}_proto")
        if ref is not None:
            S[f"{kind}_proto"] = {
                "theta_range_deg": [float(np.degrees(ref["theta"].min())),
                                    float(np.degrees(ref["theta"].max()))],
                "Tmax_hat": float(ref["T"].max()), "wall": ref["wall"],
                "success": ref["success"]}
    reel = REELS["dep"]
    S["Pi_v_peak"] = max(abs(reel(t)[1]) for t in np.linspace(0, TWO_PI, 2001))
    S["bench_payload_kg"] = BENCH.m_B * (1 - HOOK_FRAC)
    S["proto_payload_kg"] = PROTO.m_B * (1 - HOOK_FRAC)
    S["capture_speed_bench_m_s"] = float(np.linalg.norm(U_CAPTURE) * W_B * L_B)
    S["capture_speed_proto_m_s"] = float(np.linalg.norm(U_CAPTURE) * W_P * PROTO.L)
    S["bare_wire_lam_ratio"] = bare_wire(BENCH).lam / BENCH.lam
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    cache = os.path.join(ROOT, "results", "cache_manoeuvres")
    os.makedirs(cache, exist_ok=True)
    jobs = build_jobs()
    res, todo = {}, []
    for j in jobs:
        f = os.path.join(cache, j[0] + ".pkl")
        if os.path.exists(f) and not args.fresh:
            with open(f, "rb") as fh:
                res[j[0]] = pickle.load(fh)
        else:
            todo.append(j)
    print(f"{len(jobs)} jobs, {len(todo)} to run on {args.procs} processes", flush=True)
    with mp.Pool(args.procs) as pool:
        for name, out in pool.imap_unordered(run_job, todo):
            res[name] = out
            with open(os.path.join(cache, name + ".pkl"), "wb") as fh:
                pickle.dump(out, fh)
            print(f"  {name:28s} {out['wall']:7.1f} s  ok={out['success']}", flush=True)
    with open(os.path.join(ROOT, "results", "manoeuvres.pkl"), "wb") as fh:
        pickle.dump(res, fh)
    with open(os.path.join(ROOT, "results", "summary_manoeuvres.json"), "w") as fh:
        json.dump(summarise(res), fh, indent=1)
    print("done")


if __name__ == "__main__":
    main()

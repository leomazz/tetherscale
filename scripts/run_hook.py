"""Momentum-exchange (space hook) cases: payload release from a librating (pendular) tether
and from a spinning tether (rotovator), in orbit, on the saddle and on a flat table.

Usage:
    python scripts/run_hook.py [--procs N]

End body B is a hook (10 % of m_B) carrying a payload (90 %). The release is triggered by
the tether angle, as a sensor-triggered release would be: at the first passage through the
local vertical, theta = 0, moving prograde (pendular, released from theta0 = -30 deg), and at
the first return to theta = 2 pi (rotovator, spin rate sigma * W in the inertial frame).
After the release the tether is followed to two orbits and the payload in free flight until
it is 1.5 L from the centre of the table (or 0.5 rad of dimensionless time).

Benches: the 3 m bench with all groups matched, on the saddle at Pi_s = 0.153 and 0.038, and
on a flat table at the rate of Pi_s = 0.153. Reference: the 20 km prototype in orbit.
Outputs: results/hook.pkl, results/summary_hook.json.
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

import run_cases as rc  # noqa: E402
from tetherscale import (Table, TetherSystem, design_model, free_body, release,  # noqa: E402
                         simulate, simulate_events, straight_state)

G = 9.80665
L_BENCH = 3.0
HOOK = 0.1
N_ORB = 2.0
R_EXIT = 1.5          # payload followed until |r| = R_EXIT * L
DTAU_FLIGHT = 0.5     # ... or for this dimensionless time
MODES = {"pend": dict(theta0=math.radians(-30.0), sigma=None, target=0.0)}
for sig in (3, 5, 8):
    MODES[f"rot{sig}"] = dict(theta0=0.0, sigma=float(sig), target=2 * math.pi)


def bench(W):
    lam = rc.M_B_BENCH / (rc.PI_P["Pi_mB"] * L_BENCH)
    return design_model(rc.PROTO, rc.W_P, L_m=L_BENCH, W_m=W, lam_m=lam)


def envs():
    Wd = math.sqrt(0.153 * G / L_BENCH)
    Wc = math.sqrt(0.038 * G / L_BENCH)
    return {"proto": (rc.PROTO, rc.ORBIT),
            "saddle0.153": (bench(Wd), Table.saddle(Wd, mu=0.0, v_eps=rc.VEPS * Wd * L_BENCH)),
            "saddle0.038": (bench(Wc), Table.saddle(Wc, mu=0.0, v_eps=rc.VEPS * Wc * L_BENCH)),
            "flat": (bench(Wd), Table.flat(Wd))}


def unwrap(th):
    return np.unwrap(th)


def first_crossing(tau, th, target, direction=+1):
    """First tau at which th crosses target in the given direction (linear interpolation)."""
    f = direction * (th - target)
    k = np.where((f[:-1] < 0) & (f[1:] >= 0))[0]
    if len(k) == 0:
        return None
    k = k[0]
    return float(tau[k] - f[k] * (tau[k + 1] - tau[k]) / (f[k + 1] - f[k]))


def run_job(spec):
    mode, env_tag = spec
    m = MODES[mode]
    full, env = envs()[env_tag]
    tet = full.with_(m_B=full.m_B)  # hook + payload
    s = TetherSystem(tet, env)
    W, L = s.rate, tet.L
    tdot = 0.0 if m["sigma"] is None else (m["sigma"] - 1.0) * W
    y0 = straight_state(s, theta0=m["theta0"], theta_dot0=tdot)
    n_out = int(400 * N_ORB) + 1
    pre = simulate(s, y0, n_orbits=N_ORB, n_out=n_out)
    th_pre = unwrap(pre.libration())
    tau_r = first_crossing(pre.tau, th_pre, m["target"])
    out = dict(mode=mode, env=env_tag, W=W, L=L, tau=pre.tau, theta_norelease=th_pre,
               T_norelease=pre.nd_tension(), wall=pre.wall, success=bool(pre.success),
               tau_r=tau_r)
    if tau_r is None:          # e.g. no libration on the flat table
        return f"{mode}_{env_tag}", out
    m_P = (1.0 - HOOK) * tet.m_B
    box = {}

    def ev(sysm, y):
        new, y2, pay = release(sysm, y, m_P)
        box["pay"] = pay
        return new, y2
    r = simulate_events(s, y0, N_ORB, [(tau_r, ev)], n_out=n_out)
    out.update(theta=unwrap(r.libration()), T=r.nd_tension(), wall=out["wall"] + r.wall,
               success=out["success"] and bool(r.success))
    r0, v0 = box["pay"]
    t0 = tau_r / W
    fb = free_body(env, r0, v0, t0, t0 + DTAU_FLIGHT / W, scale=L, n_out=201)
    out.update(pay_tau=fb.t * W, pay_r=fb.y[0:2].T / L, pay_v0=np.asarray(v0) / (W * L),
               pay_r0=np.asarray(r0) / L)
    return f"{mode}_{env_tag}", out


def summarise(res):
    S = {}
    for mode in MODES:
        ref = res.get(f"{mode}_proto")
        if ref is None:
            continue
        S[f"{mode}_proto"] = {"tau_r": ref["tau_r"], "v_release": list(ref.get("pay_v0", [])),
                              "theta_range_deg": [float(np.degrees(ref["theta_norelease"].min())),
                                                  float(np.degrees(ref["theta_norelease"].max()))]}
        flat = res.get(f"{mode}_flat")
        for tag in ("saddle0.153", "saddle0.038", "flat"):
            r = res.get(f"{mode}_{tag}")
            if r is None:
                continue
            d = {"wall": r["wall"], "success": r["success"], "tau_r": r["tau_r"]}
            # before release: angle difference; for the rotovator also relative to the
            # gravity-gradient effect itself (orbit minus flat table)
            k = ref["tau"] <= (ref["tau_r"] if ref["tau_r"] else ref["tau"][-1])
            dth = np.abs(r["theta_norelease"][k] - ref["theta_norelease"][k])
            d["max_dtheta_pre_deg"] = float(np.degrees(dth.max()))
            if flat is not None and tag != "flat":
                gg = np.abs(flat["theta_norelease"][k] - ref["theta_norelease"][k]).max()
                d["dtheta_over_gg_effect"] = float(dth.max() / gg)
            if r["tau_r"] is not None and "pay_r" in r and "pay_r" in ref:
                d["dtau_release"] = r["tau_r"] - ref["tau_r"]
                d["dv_release"] = float(np.linalg.norm(r["pay_v0"] - ref["pay_v0"]))
                d["v_release_ref"] = float(np.linalg.norm(ref["pay_v0"]))
                # payload: position difference in the frame of the release point, at equal
                # time after release, while the reference payload is within R_EXIT
                tr = ref["pay_tau"] - ref["pay_tau"][0]
                inside = np.linalg.norm(ref["pay_r"], axis=1) <= R_EXIT
                j = int(np.where(inside)[0][-1])
                rel_m = r["pay_r"] - r["pay_r"][0]
                rel_p = ref["pay_r"] - ref["pay_r"][0]
                d["pay_dtau_exit"] = float(tr[j])
                d["pay_dr_exit"] = float(np.linalg.norm(rel_m[j] - rel_p[j]))
                d["pay_travel_exit"] = float(np.linalg.norm(rel_p[j]))
                # tether after release
                kk = ref["tau"] >= ref["tau_r"]
                d["max_dtheta_post_deg"] = float(np.degrees(
                    np.abs(r["theta"][kk] - ref["theta"][kk]).max()))
            S[f"{mode}_{tag}"] = d
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    cache = os.path.join(ROOT, "results", "cache_hook")
    os.makedirs(cache, exist_ok=True)
    jobs = [(m, e) for m in MODES for e in ("proto", "saddle0.153", "saddle0.038", "flat")]
    res, todo = {}, []
    for j in jobs:
        f = os.path.join(cache, f"{j[0]}_{j[1]}.pkl")
        if os.path.exists(f):
            with open(f, "rb") as fh:
                res[f"{j[0]}_{j[1]}"] = pickle.load(fh)
        else:
            todo.append(j)
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    with mp.Pool(args.procs) as pool:
        for name, out in pool.imap_unordered(run_job, todo):
            res[name] = out
            with open(os.path.join(cache, name + ".pkl"), "wb") as fh:
                pickle.dump(out, fh)
            print(f"  {name:22s} {out['wall']:8.1f} s  ok={out['success']}  tau_r={out['tau_r']}",
                  flush=True)
    with open(os.path.join(ROOT, "results", "hook.pkl"), "wb") as fh:
        pickle.dump(res, fh)
    with open(os.path.join(ROOT, "results", "summary_hook.json"), "w") as fh:
        json.dump(summarise(res), fh, indent=1)
    print("done")


if __name__ == "__main__":
    main()

"""Bench length study: steel-wire saddle benches of L = 6, 3, 2 and 1 m.

Usage:
    python scripts/run_bench_length.py [--procs N] [--lengths 6 3 2 1]

At a fixed slope number Pi_s the rotation rate is omega = sqrt(Pi_s g / L), and every
dimensionless group of the bench is independent of L except the bending number of the steel
wire, Pi_b,m = Pi_e^2 Pi_s g m_B / (4 pi E Pi_mB L^2). The cases below are those in which
bending may matter, run with the steel-wire Pi_b of each length:

  taut    saddle at the design point Pi_s = 0.153, frictionless, three orbits
  window  saddle at Pi_s = 0.08, Pi_f = 0.01 (the recommended window), three orbits
  mild    mild slack in the Hill field (bending effect alone), n = 10 and n = 40
  dep     deployment on the saddle at Pi_s = 0.153
  cap     capture on the saddle at Pi_s = 0.038

References: the 20 km prototype with the same n and initial state.
Outputs: results/bench_length.pkl, results/summary_bench_length.json.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_cases as rc  # noqa: E402
import run_manoeuvres as rm  # noqa: E402
from tetherscale import Orbit, Table, design_model, rms_deviation  # noqa: E402

G = 9.80665
PI_S_DESIGN, PI_S_WINDOW, PI_F_WINDOW, PI_S_CAPTURE = 0.153, 0.08, 0.01, 0.038
M_B = rc.M_B_BENCH
DEFAULT_L = (6.0, 3.0, 2.0, 1.0)


def omega(L, Pi_s):
    return math.sqrt(Pi_s * G / L)


def steel_bench(L, W, n=10):
    """Bench of length L at rate W with all groups matched, then Pi_b of the steel wire."""
    proto = rc.PROTO.with_(n_seg=n)
    lam = M_B / (rc.PI_P["Pi_mB"] * L)
    matched = design_model(proto, rc.W_P, L_m=L, W_m=W, lam_m=lam)
    fb, d = rc.steel_bending_distortion(matched, W)
    return design_model(proto, rc.W_P, L_m=L, W_m=W, lam_m=lam, distort={"Pi_b": fb}), fb, d


def saddle(W, L, Pi_f=0.0):
    return Table.saddle(W, mu=Pi_f * W**2 * L / G, v_eps=rc.VEPS * W * L)


def design_row(L):
    """Hardware numbers of the bench of length L at the design point."""
    W = omega(L, PI_S_DESIGN)
    tet, fb, d = steel_bench(L, W)
    T_B = 7.7 * tet.lam * W**2 * L**2          # mean tension at B (T_hat ~ 7.7, prototype)
    EI = rc.E_STEEL * math.pi * d**4 / 64
    return {"L": L, "omega": W, "period": 2 * math.pi / W,
            "omega_window": omega(L, PI_S_WINDOW),
            "mu_max_window": PI_F_WINDOW * PI_S_WINDOW,
            "lam": tet.lam, "spacing": tet.l0,
            # beads carry lam minus the mass of the steel line itself
            "bead_mass": (tet.lam - rm.RHO_STEEL * tet.EA / rc.E_STEEL) * tet.l0,
            "m_A": tet.m_A, "m_B": tet.m_B, "EA": tet.EA, "d_wire_mm": 1e3 * d,
            "Pi_b_distortion": fb, "Pi_b_distortion_window": steel_bench(L, omega(L, PI_S_WINDOW))[1],
            "bending_length_over_L": math.sqrt(EI / T_B) / L, "T_B": T_B,
            "saddle_depth": PI_S_DESIGN * L, "saddle_extent": (1.45 * L, 1.35 * L),
            "max_speed": 0.5 * W * L}


def build_jobs(lengths):
    jobs = []
    for L in lengths:
        tag = f"L{L:g}"
        Wd, Ww, Wc = (omega(L, p) for p in (PI_S_DESIGN, PI_S_WINDOW, PI_S_CAPTURE))
        bd = steel_bench(L, Wd)[0]
        bw = steel_bench(L, Ww)[0]
        bc = steel_bench(L, Wc)[0]
        jobs += [
            ("fix", (f"taut_{tag}", bd, saddle(Wd, L), rc.IC_TAUT, 3.0, 1e-9)),
            ("fix", (f"window_{tag}", bw, saddle(Ww, L, PI_F_WINDOW), rc.IC_TAUT, 3.0, 1e-9)),
            ("fix", (f"mild_{tag}_n10", bd, Orbit(Wd), rc.IC_SLACK["mild"], 2.0, 1e-9)),
            ("fix", (f"mild_{tag}_n40", steel_bench(L, Wd, n=40)[0], Orbit(Wd),
                     rc.IC_SLACK["mild"], 2.0, 1e-9)),
            ("man", (f"dep_{tag}", "dep", bd, saddle(Wd, L))),
            ("man", (f"cap_{tag}", "cap", bc, saddle(Wc, L))),
        ]
    return jobs


def run(job):
    kind, spec = job
    return rc.run_job(spec) if kind == "fix" else rm.run_job(spec)


def load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def references():
    """Prototype responses (same n and initial state) from the earlier runs."""
    cc = os.path.join(ROOT, "results", "cache")
    cm = os.path.join(ROOT, "results", "cache_manoeuvres")
    cv = os.path.join(ROOT, "results", "cache_convergence")
    return {"taut": load(os.path.join(cc, "A_proto.pkl")),
            "mild_n10": load(os.path.join(cv, "mild_n10.pkl")),
            "mild_n40": load(os.path.join(cv, "mild_n40.pkl")),
            "dep": load(os.path.join(cm, "dep_proto.pkl")),
            "cap": load(os.path.join(cm, "cap_proto.pkl"))}


def dev(a, b):
    return {"e_theta": rms_deviation(a["theta"], b["theta"], b["theta"]),
            "max_dtheta_deg": float(np.degrees(np.abs(a["theta"] - b["theta"]).max())),
            "e_T": rms_deviation(a["T"], b["T"], b["T"]),
            "e_TB": rms_deviation(a["T"][:, -1], b["T"][:, -1], b["T"][:, -1]),
            "slack_fraction": float(np.mean(a["T"].min(axis=1) <= 0.0)),
            "wall": a["wall"], "success": a["success"]}


def summarise(res, lengths):
    ref = references()
    S = {"design": {f"L{L:g}": design_row(L) for L in lengths}, "dev": {},
         "slack_fraction_ref": {k: float(np.mean(ref[k]["T"].min(axis=1) <= 0.0))
                                for k in ("mild_n10", "mild_n40")}}
    for name, r in res.items():
        case = name.split("_L")[0]
        key = case + ("_n40" if name.endswith("_n40") else "_n10" if case == "mild" else "")
        b = ref["taut"] if case in ("taut", "window") else ref[key]
        if len(r["tau"]) == len(b["tau"]):
            S["dev"][name] = dev(r, b)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--lengths", type=float, nargs="+", default=list(DEFAULT_L))
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    cache = os.path.join(ROOT, "results", "cache_bench_length")
    os.makedirs(cache, exist_ok=True)
    res, todo = {}, []
    for j in build_jobs(args.lengths):
        name = j[1][0]
        f = os.path.join(cache, name + ".pkl")
        if os.path.exists(f):
            res[name] = load(f)
        elif args.only is None or re.search(args.only, name):
            todo.append(j)
    todo.sort(key=lambda j: ("_n40" not in j[1][0], j[1][0]))   # slow ones first
    print(f"{len(todo)} to run on {args.procs} processes", flush=True)

    def write():
        with open(os.path.join(ROOT, "results", "summary_bench_length.json"), "w") as fh:
            json.dump(summarise(res, args.lengths), fh, indent=1)
    with mp.Pool(args.procs) as pool:
        for name, out in pool.imap_unordered(run, todo):
            res[name] = out
            with open(os.path.join(cache, name + ".pkl"), "wb") as fh:
                pickle.dump(out, fh)
            print(f"  {name:18s} {out['wall']:8.1f} s  ok={out['success']}", flush=True)
            write()
    with open(os.path.join(ROOT, "results", "bench_length.pkl"), "wb") as fh:
        pickle.dump(res, fh)
    write()
    print("done")


if __name__ == "__main__":
    main()

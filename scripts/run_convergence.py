"""Convergence of the results with the number of segments n (10, 20, 40).

Usage:
    python scripts/run_convergence.py [--procs N] [--n 10 20 40]

For every n the same cases are run: free taut libration, mild and severe slack, the
saddle testbed at the bench design point, and the three manoeuvres. Two measures are
reported: the deviation of each response from the finest discretisation, and the
testbed (or similarity) deviation evaluated at each n, to check whether the conclusions of
the paper depend on n. The axial damping coefficient C_A is kept (a material property).

Outputs: results/convergence.pkl and results/summary_convergence.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_cases as rc  # noqa: E402
import run_manoeuvres as rm  # noqa: E402
from tetherscale import design_model, rms_deviation  # noqa: E402

KINDS = ("taut", "mild", "severe", "saddle", "dep", "ret", "cap", "cap_saddle",
         "bend_mild", "bend_severe")
FB_STEEL, _ = rc.steel_bending_distortion(rc.bench_tether(), rc.W_B)


def tethers(n):
    p = rc.PROTO.with_(n_seg=n)
    b = design_model(p, rc.W_P, L_m=rc.L_B, W_m=rc.W_B, lam_m=rc.LAM_B)
    b25 = design_model(p, rc.W_P, L_m=rc.L_B, W_m=0.25, lam_m=rc.LAM_B)
    return p, b, b25


def build_jobs(ns):
    jobs = []
    for n in ns:
        p, b, b25 = tethers(n)
        jobs += [("fix", (f"taut_n{n}", p, rc.ORBIT, rc.IC_TAUT, 3.0, 1e-9)),
                 ("fix", (f"mild_n{n}", p, rc.ORBIT, rc.IC_SLACK["mild"], 2.0, 1e-9)),
                 ("fix", (f"severe_n{n}", p, rc.ORBIT, rc.IC_SLACK["severe"], 2.0, 1e-9)),
                 ("fix", (f"saddle_n{n}", b, rm.saddle(rc.W_B), rc.IC_TAUT, 3.0, 1e-9)),
                 ("man", (f"dep_n{n}", "dep", p, rc.ORBIT)),
                 ("man", (f"ret_n{n}", "ret", p, rc.ORBIT)),
                 ("man", (f"cap_n{n}", "cap", p, rc.ORBIT)),
                 ("man", (f"cap_saddle_n{n}", "cap", b25, rm.saddle(0.25)))]
        bs = design_model(p, rc.W_P, L_m=rc.L_B, W_m=rc.W_B, lam_m=rc.LAM_B,
                          distort={"Pi_b": FB_STEEL})  # steel wire: bending distorted
        for lvl in ("mild", "severe"):
            jobs.append(("fix", (f"bend_{lvl}_n{n}", bs, rc.Orbit(rc.W_B), rc.IC_SLACK[lvl],
                                 2.0, 1e-9)))
    return jobs


def run(job):
    kind, spec = job
    name, out = rc.run_job(spec) if kind == "fix" else rm.run_job(spec)
    out["n"] = int(name.rsplit("_n", 1)[1])
    return name, out


def end_B(T):
    """Tension in the segment attached to end body B (comparable across n)."""
    return T[:, -1]


def slack_fraction(T):
    return float(np.mean(T.min(axis=1) <= 0.0))


def summarise(res, ns):
    nref = max(ns)
    S = {"n": ns, "conv": {}, "testbed": {}}
    for k in KINDS:
        ref = res.get(f"{k}_n{nref}")
        if ref is None:
            continue
        for n in ns:
            r = res.get(f"{k}_n{n}")
            if r is None or len(r["tau"]) != len(ref["tau"]):
                continue
            S["conv"][f"{k}_n{n}"] = {
                "e_theta": rms_deviation(r["theta"], ref["theta"], ref["theta"]),
                "max_dtheta_deg": float(np.degrees(np.abs(r["theta"] - ref["theta"]).max())),
                "e_TB": rms_deviation(end_B(r["T"]), end_B(ref["T"]), end_B(ref["T"])),
                "TBmax_ratio": float(end_B(r["T"]).max() / end_B(ref["T"]).max()),
                "slack_fraction": slack_fraction(r["T"]),
                "wall": r["wall"], "success": r["success"]}
    # testbed deviation at each n (saddle vs orbit, same n)
    for n in ns:
        for model, ref in (("saddle", "taut"), ("cap_saddle", "cap")):
            a, b = res.get(f"{model}_n{n}"), res.get(f"{ref}_n{n}")
            if a is None or b is None:
                continue
            S["testbed"][f"{model}_n{n}"] = {
                "e_theta": rms_deviation(a["theta"], b["theta"], b["theta"]),
                "max_dtheta_deg": float(np.degrees(np.abs(a["theta"] - b["theta"]).max())),
                "freq_ratio": rc.lib_freq(a["tau"], a["theta"]) / rc.lib_freq(b["tau"], b["theta"])
                if model == "saddle" else None}
    # effect of the bending (steel) distortion on the slack cases, at each n
    S["bending"] = {}
    for n in ns:
        for lvl in ("mild", "severe"):
            a, b = res.get(f"bend_{lvl}_n{n}"), res.get(f"{lvl}_n{n}")
            if a is None or b is None:
                continue
            S["bending"][f"{lvl}_n{n}"] = {
                "e_theta": rms_deviation(a["theta"], b["theta"], b["theta"]),
                "e_D": rms_deviation(a["D"], b["D"], b["D"]),
                "e_T": rms_deviation(a["T"], b["T"], b["T"]),
                "Tmax_ratio": float(a["T"].max() / b["T"].max()),
                "slack_fraction": slack_fraction(a["T"]),
                "slack_fraction_ref": slack_fraction(b["T"])}
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--n", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--only", default=None, help="regex on case names")
    args = ap.parse_args()
    cache = os.path.join(ROOT, "results", "cache_convergence")
    os.makedirs(cache, exist_ok=True)
    jobs = build_jobs(args.n)
    res, todo = {}, []
    import re
    for j in jobs:
        name = j[1][0]
        f = os.path.join(cache, name + ".pkl")
        if os.path.exists(f):
            with open(f, "rb") as fh:
                res[name] = pickle.load(fh)
        elif args.only is None or re.search(args.only, name):
            todo.append(j)
    # longest (finest) jobs first
    todo.sort(key=lambda j: -int(j[1][0].rsplit("_n", 1)[1]))
    print(f"{len(jobs)} jobs, {len(todo)} to run on {args.procs} processes", flush=True)
    with mp.Pool(args.procs) as pool:
        for name, out in pool.imap_unordered(run, todo):
            res[name] = out
            with open(os.path.join(cache, name + ".pkl"), "wb") as fh:
                pickle.dump(out, fh)
            print(f"  {name:20s} {out['wall']:8.1f} s  ok={out['success']}", flush=True)
            with open(os.path.join(ROOT, "results", "summary_convergence.json"), "w") as fh:
                json.dump(summarise(res, args.n), fh, indent=1)
    with open(os.path.join(ROOT, "results", "convergence.pkl"), "wb") as fh:
        pickle.dump(res, fh)
    with open(os.path.join(ROOT, "results", "summary_convergence.json"), "w") as fh:
        json.dump(summarise(res, args.n), fh, indent=1)
    print("done")


if __name__ == "__main__":
    main()

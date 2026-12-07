"""Release cases for Fig. S1 only.

The figure shows the rotovators until the release and the payload afterwards, so their runs
stop shortly after the release instant; the pendular hook is followed for two orbits, as in
run_hook.py. The numbers of Table S2 come from run_hook.py, not from this script.
Output: results/hook.pkl.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import run_hook as rh  # noqa: E402

HORIZON = {"pend": 2.0, "rot3": 0.8, "rot8": 0.2}   # orbits; release at 0.70 and 0.15 orbit


def job(spec):
    mode, env_tag = spec
    rh.N_ORB = HORIZON[mode]
    return rh.run_job(spec)


def specs():
    return [(m, e) for m in HORIZON for e in ("proto", "saddle0.153", "saddle0.038", "flat")]

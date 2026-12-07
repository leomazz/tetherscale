# tetherscale

Lumped-mass simulator and similarity tools for space tethers, written in plain Python
(NumPy + SciPy, no FEM package). It solves the planar dynamics of a tether with two end
bodies in two environments that share the same internal-force model:

| Environment | Frame | Use |
|---|---|---|
| `Orbit(Omega)` | Hill (Clohessy–Wiltshire) frame of a circular orbit | prototype and scaled orbital models |
| `Table.saddle(omega, mu=...)` | rotating table with a curved surface `z = -cx x² + cy y²` | ground testbed that reproduces the gravity-gradient potential |
| `Table.flat(omega)` | flat rotating table | reference for what a flat turntable cannot do |

The saddle with `cx = ω²/g`, `cy = ω²/(2g)` makes the potential `g h − ½ω²(x²+y²)` equal to
the Hill potential `−(3/2)ω²x²` exactly. The table equations are derived from the
Lagrangian of a particle constrained to the surface in the rotating frame, so the
vertical-inertia and slope effects are retained (no small-slope approximation).

## Model

* Tether: `n_seg` straight segments, unilateral Kelvin–Voigt axial law (tension only),
  optional discrete bending springs `E_b = (EI/l0)(1 − t_a·t_b)`.
* End bodies: point masses lumped into the first and last nodes.
* Table: regularised Coulomb friction `μ N` on every node (air pucks / beads).
* Integration: SciPy `solve_ivp`, Radau IIA with the banded Jacobian pattern by default
  (the axial modes are ~√Π_e times faster than the libration).

## Manoeuvres (v0.2)

* `Reel(ell0, ell1, tau0, tau1)`: deployment or retrieval at end body A with a prescribed
  deployed length `L_d = L * ell(tau)`. The deployed line is split into equal segments and the
  line material is passed between nodes with a momentum-conserving (upwind) flux; the line
  stored on the reel is part of A. With a light, stiff line the libration converges to the
  variable-length dumbbell `theta'' + 2 (L'/L)(theta' + W) + 3 W^2 sin cos = 0` (tested).
* `capture(system, y, m_P, u_rel)`: perfectly inelastic capture of a payload by end body B;
  `simulate_events` integrates across such events.
* `release(system, y, m_P)`: payload release from end body B (space hook / rotovator); returns
  the lighter system, the state and the payload position and velocity. `free_body(env, r0, v0,
  t0, t_end, scale)` flies the payload in the Hill field or on the table (checked against the
  Clohessy-Wiltshire solution).

```python
s = TetherSystem(model, Table.saddle(0.25), Reel(0.25, 1.0, 0.0, 2 * np.pi))
r = simulate(s, straight_state(s), n_orbits=2)
```

`python scripts/run_manoeuvres.py` runs deployment, retrieval and capture for the prototype,
the scaled model in the Hill field, on the saddle (two rates, with and without friction) and
with a bare line (no beads); results in `results/summary_manoeuvres.json` (~5 min on 2 cores).

`python scripts/run_hook.py` runs the release from a pendular hook (released at the local
vertical) and from rotovators with spin ratio sigma = 3, 5, 8 (released after one revolution),
for the prototype, the 3 m scaled model on the saddle (Pi_s = 0.153 and 0.038) and on a flat table.
The release is triggered by the tether angle. Results in `results/summary_hook.json`; the
rotovator cases at Pi_s = 0.153 are slow (up to 1.5 h each).

## Convergence in the number of segments

`python scripts/run_convergence.py` repeats the main cases with n = 10, 20 and 40
(~1.5 h on 2 cores). Taut libration, manoeuvres and testbed deviations are independent of n;
slack and snap responses are not converged at n = 40, and the effect of the steel-wire bending
distortion on them grows with n (its bending length, ~0.006 L, is shorter than the segments).
Results in `results/summary_convergence.json`.

## Length of the scaled model

`python scripts/run_bench_length.py` runs steel-wire scaled models of 6, 3, 2 and 1 m on the saddle at the same
slope number. At fixed Pi_s the rate is omega = sqrt(Pi_s g / L) and EA, masses, tension and the
friction requirement do not depend on L; only the bending distortion of the wire grows as 1/L^2.
Taut, window-limit, deployment and capture deviations are the same at every length; mild slack
degrades at 2 m and 1 m. Results in `results/summary_bench_length.json`.

## Dimensionless numbers

| Number | Definition | Meaning |
|---|---|---|
| Π_e | EA / (λ Ω² L²) | axial stiffness (elastic wave speed vs ΩL) |
| Π_mA, Π_mB | m / (λ L) | end-mass ratios |
| Π_c | C_A Ω / EA | axial damping |
| Π_b | EI / (λ Ω² L⁴) | bending stiffness (diameter enters here) |
| Π_s | ω² L / g | testbed slope / vertical inertia |
| Π_f | μ g / (ω² L) | testbed friction |
| Π_p | Δa_p / (Ω² L) | differential perturbing acceleration on the end bodies (drag, SRP) |
| Π_v | L̇_d / (W L) | reel rate (deployment / retrieval) |
| Π_mP | m_P / (λ L) | captured payload |

`design_model(proto, W_p, L_m, W_m, lam_m, distort={...})` returns a model tether with all
dimensionless numbers equal to the prototype's, or deliberately distorted.

## Install and run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -e ".[test]"
pytest                                  # 11 tests, ~30 s
python scripts/run_cases.py             # all case studies (see note below)
python scripts/make_figures.py          # paper figures -> figures/
```

`run_cases.py` uses `multiprocessing` with the `__main__` guard, so it runs on Windows as
well; use all cores with `--procs N`. Each case is cached in `results/cache/`, so an
interrupted run resumes where it stopped (`--fresh` ignores the cache). Most cases take
10-100 s; the friction-dominated table cases at high slope number (Pi_s >= 0.15 with
Pi_f >= 0.01) are very stiff and take from 15 min to over an hour each. Four of them
(`D_saddle_w0.7_pf0.03`, `D_saddle_w1_pf0.01/0.03/0.1`) were not completed for the paper;
`--cached-only` writes `results/summary.json` from the cached cases and lists the missing
ones under `not_computed`. `--quick` gives a coarse smoke test in a few minutes.
`--only REGEX` runs only the uncached cases whose name matches (e.g. `--only "^E_"` for the
short Dyneema tethers on the prototype orbit; the 632 m slack case is integrated with a
relative tolerance of 1e-7, since at 1e-9 the step collapses at the snaps). Runs with Pi_e more than ~10^3 times the
prototype value become very slow (factor 10^4 did not finish in 2 h) and are not included.

## Minimal example

```python
import numpy as np
from tetherscale import *

orbit = Orbit.circular(400e3)
proto = homogeneous_tether(L=20e3, n_seg=10, E=110e9, rho=975, d=1e-3, m_A=500, m_B=50)
proto = proto.with_(CA=axial_damping_for_ratio(proto, 0.02))

# 6 m scaled model on a saddle table spinning at 0.5 rad/s
lam = 1.0 / (pi_groups(proto, orbit.Omega)["Pi_mB"] * 6.0)    # 1 kg end puck
model = design_model(proto, orbit.Omega, L_m=6.0, W_m=0.5, lam_m=lam)

s = TetherSystem(model, Table.saddle(0.5, mu=1e-4))
r = simulate(s, straight_state(s, theta0=np.deg2rad(20)), n_orbits=3)
tau, theta = r.tau, r.libration()       # dimensionless time, libration angle
```

## Layout

```
src/tetherscale/   params.py, dynamics.py, simulate.py, similarity.py
tests/             conservation, sqrt(3) libration frequency, exact similarity, small-slope limit,
                   reel flux, release and free flight
scripts/           run_cases.py, run_manoeuvres.py, run_hook.py, run_convergence.py,
                   run_bench_length.py, fig1_nodes.py, make_figures.py
results/           summary*.json (numbers quoted in the paper); cases.pkl and cache/ are generated
figures/           output of make_figures.py (generated)
```

## Limitations of version 0.2

Planar motion only (no out-of-plane libration), circular reference orbit, linearised
gravity gradient (L ≪ orbital radius), point-mass end bodies without attitude, bead model
without distributed aerodynamic drag. The space-elevator (rotating Earth frame, tapered
section, climbers) and 3-D versions are planned on the same internal-force routine.

## Paper

The code reproduces every result and figure of

L. M. Mazzariol, A. Fenili, *Distorted similarity of space tethers and a rotating saddle that
reproduces the gravity-gradient field on the ground*, submitted to Acta Astronautica.

## Authors and development

The model and the code are by Leonardo M. Mazzariol. The Python code was ported from the
author's earlier MATLAB lumped-mass tether models with the assistance of Claude Code
(Anthropic), an AI coding tool, which was also used for debugging. The model equations, the
choice of cases and the verification of the results are the author's, who takes full
responsibility for the code. The AI tool is not an author.

## License

MIT (see `LICENSE`).

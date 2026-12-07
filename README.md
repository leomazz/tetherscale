# tetherscale

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24945940.svg)](https://doi.org/10.5281/zenodo.24945940)

Lumped-mass simulator and similarity tools for space tethers, in Python (NumPy and SciPy).
It solves the planar dynamics of a tether with two end bodies in two environments that share
the same internal-force model:

| Environment | Frame | Use |
|---|---|---|
| `Orbit(Omega)` | Hill frame of a circular orbit | prototype and scaled models in orbit |
| `Table.saddle(omega, mu=...)` | rotating table with the surface `h = (ω²/2g)(y² − 2x²)` | ground testbed that reproduces the gravity-gradient potential |
| `Table.flat(omega)` | flat rotating table | reference without the gravity-gradient field |

The table equations are derived from the Lagrangian of a particle on the surface in the
rotating frame, without a small-slope approximation. Deployment and retrieval (`Reel`),
capture (`capture`) and payload release (`release`, `free_body`) are included.

## Installation

Python 3.9 or later. In a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest                             # 11 tests, about 30 s
```

The results of the paper were obtained with Python 3.13, NumPy 2.5, SciPy 1.18 and
Matplotlib 3.11.

## Reproducing the paper

| Script | Results | Paper |
|---|---|---|
| `scripts/run_cases.py` | `results/summary.json` | Sections 4 and 5.1–5.5; Figs. 2–5 |
| `scripts/run_manoeuvres.py` | `results/summary_manoeuvres.json` | Section 5.7; Fig. 6 |
| `scripts/run_hook.py` | `results/summary_hook.json` | Section 5.8; Supplementary S3 |
| `scripts/run_bench_length.py` | `results/summary_bench_length.json` | Section 5.6; Table 3 |
| `scripts/run_convergence.py` | `results/summary_convergence.json` | Supplementary S1 |
| `scripts/fig1_nodes.py` | `results/fig1_nodes.pkl` | Fig. 1b |
| `scripts/run_hook_fig.py` | `results/hook.pkl` | Fig. S1 (short runs, up to the release) |
| `scripts/make_figures.py` | `figures/` | Figs. 1–6 and S1 |

The scripts run the cases in parallel (`--procs N` sets the number of processes). Most cases
take from 10 s to 2 min; the saddle cases with large slope and friction numbers and the
rotovator releases at `Pi_s = 0.153` take from several minutes to over an hour. Four saddle
cases (`Pi_s >= 0.3` with `Pi_f >= 0.01`) did not complete and are missing from Fig. 5c.
The `results/summary*.json` files in this repository hold the numbers quoted in the paper.

## Minimal example

```python
import numpy as np
from tetherscale import *

orbit = Orbit.circular(400e3)
proto = homogeneous_tether(L=20e3, n_seg=10, E=110e9, rho=975, d=1e-3, m_A=500, m_B=50)
proto = proto.with_(CA=axial_damping_for_ratio(proto, 0.02))

# 6 m scaled model on a saddle spinning at 0.5 rad/s, 1 kg end body B
lam = 1.0 / (pi_groups(proto, orbit.Omega)["Pi_mB"] * 6.0)
model = design_model(proto, orbit.Omega, L_m=6.0, W_m=0.5, lam_m=lam)

s = TetherSystem(model, Table.saddle(0.5, mu=1e-4))
r = simulate(s, straight_state(s, theta0=np.deg2rad(20)), n_orbits=3)
tau, theta = r.tau, r.libration()
```

`design_model` returns a model with all dimensionless numbers equal to those of the
prototype, or with selected numbers distorted (`distort={"Pi_e": 10.0}`, for instance).

## Dimensionless numbers

| Number | Definition | Meaning |
|---|---|---|
| Π_e | EA / (λ Ω² L²) | axial stiffness |
| Π_mA, Π_mB | m / (λ L) | end masses |
| Π_c | C_A Ω / EA | axial damping |
| Π_b | EI / (λ Ω² L⁴) | bending stiffness |
| Π_s | ω² L / g | slope of the saddle |
| Π_f | μ g / (ω² L) | friction on the table |
| Π_p | Δa_p / (Ω² L) | perturbing accelerations on the end bodies |
| Π_v | L̇_d / (W L) | reel rate |
| Π_mP | m_P / (λ L) | captured or released payload |

## Layout

```
src/tetherscale/   params.py, dynamics.py, simulate.py, similarity.py
tests/             test_core.py
scripts/           simulation and figure scripts (table above)
results/           summary*.json, fig1_nodes.pkl
```

## Limitations

Planar motion only, circular reference orbit, linearised gravity gradient (tether short
compared with the orbital radius), point-mass end bodies without attitude, and no
aerodynamic drag on the floating bodies. Slack and snap responses are not converged with
respect to the number of segments (Supplementary Material, Section S1).

## Paper and citation

L. M. Mazzariol, A. Fenili, *Distorted similarity of space tethers and a rotating saddle that
reproduces the gravity-gradient field on the ground*, submitted to Acta Astronautica.

Code: L. M. Mazzariol, *tetherscale* v0.2.0, Zenodo, https://doi.org/10.5281/zenodo.24945940.

## Authors and development

The model is by André Fenili and Leonardo M. Mazzariol, and the code is by Leonardo M.
Mazzariol. The lumped-mass formulation comes from earlier MATLAB models of planar tethers
(2019–2020). For this work it was rewritten in Python and extended to the rotating saddle, to
variable length, and to capture and release. The Python code, including these extensions, was
written with the assistance of Claude Code (Anthropic), an AI coding tool, which was also used
for debugging. The model equations, the choice of the cases and the verification of the
results are the authors': the code was checked against the Jacobi integral, the libration
frequency of the rigid dumbbell, the closed-form free flight in the Hill frame and the
complete-similarity cases of the paper. L. M. Mazzariol is responsible for the code; the AI
tool is not an author.

## License

MIT (see `LICENSE`).

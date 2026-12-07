"""Initial conditions, time integration and non-dimensional post-processing."""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.integrate import solve_ivp

from .dynamics import TetherSystem
from .params import Table, Tether


def straight_state(system: TetherSystem, theta0: float = 0.0, stretch: float = 1.0,
                   theta_dot0: float = 0.0, radial_rate: float = 0.0,
                   bow: float = 0.0) -> np.ndarray:
    # With a reel, the chord refers to the length deployed at t = 0.
    """Straight tether at angle ``theta0`` (from the radial x axis) with its centre of mass
    at the origin.

    ``stretch`` scales the chord (1 = unstretched, < 1 = slack).
    ``theta_dot0`` imposes a rigid rotation rate and ``radial_rate`` a uniform elongation rate
    [1/s] about the centre of mass (negative = nodes moving inwards, i.e. a slackening tether).
    ``bow`` adds a transverse half-sine offset of amplitude ``bow * L`` (a curved, slack shape
    when combined with ``stretch < 1``).
    """
    tet = system.tether
    L0, _ = system.deployed(0.0)
    s_coord = np.linspace(0.0, L0 * stretch, tet.n_seg + 1)
    m = system.masses(0.0)
    s_cm = np.sum(m * s_coord) / np.sum(m)
    rho = s_coord - s_cm
    e = np.array([np.cos(theta0), np.sin(theta0)])
    n = np.array([-np.sin(theta0), np.cos(theta0)])
    w = bow * L0 * np.sin(np.pi * s_coord / s_coord[-1])
    w = w - np.sum(m * w) / np.sum(m)
    q = rho[:, None] * e[None, :] + w[:, None] * n[None, :]
    if isinstance(system.env, Table):
        q = _lay_on_surface(system, q)
    rho_t = q @ e
    v = rho_t[:, None] * (theta_dot0 * n[None, :] + radial_rate * e[None, :])
    return TetherSystem.pack(q, v)


def _lay_on_surface(system: TetherSystem, q2: np.ndarray, iters: int = 200,
                    tol: float = 1e-13) -> np.ndarray:
    """Adjust the plan-view shape so that every 3-D chord on the curved table keeps the length
    it had in the plane (i.e. the same strain state as the orbital initial condition), with
    the mass-weighted plan-view centroid at the table axis."""
    env, m = system.env, system.masses(0.0)
    target = np.linalg.norm(np.diff(q2, axis=0), axis=1)
    q = q2.copy()
    for _ in range(iters):
        seg = np.diff(q, axis=0)
        z = env.h(q[:, 0], q[:, 1])
        chord = np.sqrt(np.sum(seg**2, axis=1) + np.diff(z) ** 2)
        k = target / chord
        if np.max(np.abs(k - 1.0)) < tol:
            break
        seg = seg * k[:, None]
        q = np.vstack([q[:1], q[:1] + np.cumsum(seg, axis=0)])
        q -= np.sum(m[:, None] * q, axis=0) / np.sum(m)
    return q


@dataclass
class Result:
    system: TetherSystem
    t: np.ndarray
    y: np.ndarray  # (n_state, n_t)
    wall: float
    nfev: int
    success: bool

    # -------- dimensional series
    @property
    def q(self):
        N = self.system.N
        return self.y[: 2 * N].T.reshape(-1, N, 2)

    def libration(self) -> np.ndarray:
        q = self.q
        d = q[:, -1, :] - q[:, 0, :]
        return np.unwrap(np.arctan2(d[:, 1], d[:, 0]))

    def end_distance(self) -> np.ndarray:
        q = self.q
        return np.linalg.norm(q[:, -1, :] - q[:, 0, :], axis=1)

    def tension(self) -> np.ndarray:
        """Tension history (n_t, n_seg)."""
        return np.array([self.system.tensions(self.y[:, k], self.t[k])
                         for k in range(self.y.shape[1])])

    def jacobi(self) -> np.ndarray:
        return np.array([self.system.jacobi(self.y[:, k]) for k in range(self.y.shape[1])])

    # -------- non-dimensional series
    @property
    def tau(self):
        return self.t * self.system.rate

    def nd_positions(self):
        return self.q / self.system.tether.L

    def nd_tension(self):
        tet = self.system.tether
        return self.tension() / (tet.lam * self.system.rate**2 * tet.L**2)

    def nd_end_distance(self):
        return self.end_distance() / self.system.tether.L


def simulate(system: TetherSystem, y0: np.ndarray, n_orbits: float = 3.0, n_out: int = 1201,
             method: str = "Radau", rtol: float = 1e-9, atol: float | None = None,
             max_step: float | None = None) -> Result:
    """Integrate for ``n_orbits`` periods of the reference rate (2 pi / rate each).

    The axial modes are much faster than the libration (ratio ~ sqrt(Pi_e)), so the default
    is the implicit Radau IIA method with the banded Jacobian sparsity of the chain.
    Absolute tolerances are scaled by L (positions) and L*rate (velocities), which makes the
    integration error itself similar between model and prototype.
    """
    W = system.rate
    t_end = n_orbits * 2.0 * np.pi / W
    t_eval = np.linspace(0.0, t_end, n_out)
    return _integrate(system, y0, 0.0, t_end, t_eval, method, rtol, atol, max_step)


def _integrate(system, y0, t0_, t_end, t_eval, method="Radau", rtol=1e-9, atol=None,
               max_step=None) -> Result:
    W = system.rate
    if atol is None:
        L = system.tether.L
        scale = np.concatenate([np.full(2 * system.N, L), np.full(2 * system.N, L * W)])
        atol = rtol * scale
    kw = {}
    if max_step is not None:
        kw["max_step"] = max_step
    if method in ("Radau", "BDF"):
        kw["jac_sparsity"] = system.jac_sparsity()
    t0 = time.perf_counter()
    sol = solve_ivp(system.rhs, (t0_, t_end), y0, method=method, t_eval=t_eval,
                    rtol=rtol, atol=atol, **kw)
    wall = time.perf_counter() - t0
    return Result(system, sol.t, sol.y, wall, sol.nfev, sol.success)


def capture(system: TetherSystem, y: np.ndarray, m_P: float, u_rel) -> tuple:
    """Perfectly inelastic capture of a point mass ``m_P`` by end body B.

    ``u_rel`` is the payload velocity relative to B in the plan view of the rotating frame.
    On the table both bodies slide on the same tangent plane, so the plan-view momentum
    balance is exact. Returns the new system (m_B increased) and the post-capture state.
    """
    q, v = system.unpack(y)
    if system.reel is not None:
        raise NotImplementedError("capture with an active reel")
    m_B = system.masses(0.0)[-1]
    v = v.copy()
    v[-1] = v[-1] + m_P * np.asarray(u_rel, float) / (m_B + m_P)
    new = system.with_tether(system.tether.with_(m_B=system.tether.m_B + m_P))
    return new, TetherSystem.pack(q, v)


def release(system: TetherSystem, y: np.ndarray, m_P: float) -> tuple:
    """Release of a payload of mass ``m_P`` carried by end body B.

    The velocity of B is unchanged at the instant of release. Returns the new system (m_B
    reduced) with the unchanged state, and the plan-view position and velocity of the payload.
    """
    if system.reel is not None:
        raise NotImplementedError("release with an active reel")
    if not 0.0 < m_P < system.tether.m_B:
        raise ValueError("m_P must be smaller than m_B")
    q, v = system.unpack(y)
    new = system.with_tether(system.tether.with_(m_B=system.tether.m_B - m_P))
    return new, y.copy(), (q[-1].copy(), v[-1].copy())


def free_body(env, r0, v0, t0: float, t_end: float, scale: float, n_out: int = 401,
              **kw) -> Result:
    """Free flight of a point mass in ``env`` (Hill field or table surface), from (r0, v0)
    at time t0; ``scale`` is the length used for the tolerances (the tether length).
    Implemented as two uncoupled nodes (EA = 0); node 0 is the body."""
    tet = Tether(L=scale, n_seg=1, EA=0.0, lam=0.0, m_A=1.0, m_B=1.0)
    s = TetherSystem(tet, env)
    q = np.array([r0, np.asarray(r0, float) + [0.0, 1e-3 * scale]])
    v = np.array([v0, [0.0, 0.0]])
    return _integrate(s, TetherSystem.pack(q, v), t0, t_end, np.linspace(t0, t_end, n_out), **kw)


def simulate_events(system: TetherSystem, y0: np.ndarray, n_orbits: float, events,
                    n_out: int = 1201, **kw) -> Result:
    """Integrate across discrete events. ``events`` is a list of (tau_e, fn) with
    fn(system, y) -> (system, y); output samples are uniform in time over the whole run and
    the event instants are added to the integration intervals."""
    W = system.rate
    t_end = n_orbits * 2.0 * np.pi / W
    t_all = np.linspace(0.0, t_end, n_out)
    cuts = [0.0] + [tau / W for tau, _ in events] + [t_end]
    ts, ys, wall, nfev, ok = [], [], 0.0, 0, True
    y, sysm = y0, system
    for k in range(len(cuts) - 1):
        a, b = cuts[k], cuts[k + 1]
        sel = t_all[(t_all >= a) & ((t_all < b) if k < len(cuts) - 2 else (t_all <= b))]
        r = _integrate(sysm, y, a, b, np.unique(np.concatenate([sel, [b]])), **kw)
        keep = np.isin(r.t, sel)
        ts.append(r.t[keep]); ys.append(r.y[:, keep])
        wall += r.wall; nfev += r.nfev; ok &= r.success
        y = r.y[:, -1]
        if k < len(events):
            sysm, y = events[k][1](sysm, y)
    return Result(sysm, np.concatenate(ts), np.concatenate(ys, axis=1), wall, nfev, ok)


def rms_deviation(a: np.ndarray, b: np.ndarray, normalise_by: np.ndarray | None = None) -> float:
    """RMS of a - b, optionally normalised by the peak-to-peak range of ``normalise_by``."""
    r = float(np.sqrt(np.mean((a - b) ** 2)))
    if normalise_by is not None:
        span = float(np.ptp(normalise_by))
        return r / span if span > 0 else r
    return r

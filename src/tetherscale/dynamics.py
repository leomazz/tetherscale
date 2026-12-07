"""Equations of motion of the planar lumped-mass tether.

Two environments share the same internal-force routine:

* :class:`~tetherscale.params.Orbit` - Hill (Clohessy-Wiltshire) frame of a circular orbit,
  r'' + 2 Omega x r' = 3 Omega^2 x e_x + F/m   (planar part)
* :class:`~tetherscale.params.Table` - rotating table with a curved surface z = h(x, y).
  The constrained equations are derived exactly from the Lagrangian of a particle on the
  surface in the rotating frame (no small-slope approximation):

      (I + p p^T) q'' = -p (q'^T H q') + 2 omega (y', -x') + omega^2 q - g p + Q/m

  with p = grad h, H = hess h and Q the generalised force (J^T F, J = d r3 / d q).

Internal forces: unilateral Kelvin-Voigt segments (tension only) and optional discrete bending
springs E_b = k (1 - t_a . t_b), k = EI / l0, at interior nodes.

Deployment / retrieval (optional :class:`Reel` at end body A): the deployed length L(t) is
divided into n equal segments, l0 = L(t)/n, so the nodes are not material points. Line
material leaves (or enters) the reel at A and is passed from node to node; with the upwind
choice for the velocity of the transferred material the nodal equations become

    m_j a_j = F_j + q_j (v_{j-1} - v_j)              (deployment, q_j > 0)
    m_j a_j = F_j + |q_{j+1}| (v_{j+1} - v_j)        (retrieval)

with inertial velocities and q_j = lam L' (n - j + 1/2)/n the mass flow from node j-1 to j.
The total linear momentum is conserved exactly. The mass stored in the reel is part of A.
"""
from __future__ import annotations

import numpy as np

from .params import Orbit, Table, Tether


def segment_kinematics(r: np.ndarray, v: np.ndarray, l0: float, l0_dot: float = 0.0):
    """Return unit tangents, lengths, strain and strain rate of every segment.

    With a time-varying unstretched length (reel), the strain rate is the total derivative of
    eps = l/l0 - 1, so that paying out line at constant strain gives no damping force.
    """
    e = r[1:] - r[:-1]
    ln = np.linalg.norm(e, axis=1)
    t = e / ln[:, None]
    eps = ln / l0 - 1.0
    eps_dot = np.einsum("ij,ij->i", t, v[1:] - v[:-1]) / l0 - (ln / l0) * (l0_dot / l0)
    return t, ln, eps, eps_dot


def axial_tension(tether: Tether, eps: np.ndarray, eps_dot: np.ndarray) -> np.ndarray:
    T = tether.EA * eps + tether.CA * eps_dot
    T = np.where(eps > 0.0, np.maximum(T, 0.0), 0.0)
    return T


def internal_forces(tether: Tether, r: np.ndarray, v: np.ndarray, l0: float | None = None,
                    l0_dot: float = 0.0):
    """Nodal forces from axial segments and bending springs. Works in 2-D or 3-D.

    Returns (forces, tension per segment).
    """
    if l0 is None:
        l0 = tether.l0
    t, ln, eps, eps_dot = segment_kinematics(r, v, l0, l0_dot)
    T = axial_tension(tether, eps, eps_dot)
    F = np.zeros_like(r)
    Ft = T[:, None] * t
    F[:-1] += Ft
    F[1:] -= Ft

    if tether.EI > 0.0 and tether.n_seg >= 2:
        k = tether.EI / l0
        ta, tb = t[:-1], t[1:]
        la, lb = ln[:-1], ln[1:]
        c = np.einsum("ij,ij->i", ta, tb)[:, None]
        dEa = -k * (tb - c * ta) / la[:, None]  # dE/d e_a
        dEb = -k * (ta - c * tb) / lb[:, None]  # dE/d e_b
        F[:-2] += dEa
        F[1:-1] += -dEa + dEb
        F[2:] += -dEb
    return F, T


def elastic_energy(tether: Tether, r: np.ndarray) -> float:
    e = r[1:] - r[:-1]
    ln = np.linalg.norm(e, axis=1)
    eps = ln / tether.l0 - 1.0
    U = 0.5 * tether.EA * tether.l0 * np.sum(np.where(eps > 0, eps, 0.0) ** 2)
    if tether.EI > 0.0 and tether.n_seg >= 2:
        t = e / ln[:, None]
        c = np.einsum("ij,ij->i", t[:-1], t[1:])
        U += tether.EI / tether.l0 * np.sum(1.0 - c)
    return float(U)


class Reel:
    """Prescribed deployed length L(t) = L * ell(tau), tau = W t, at end body A.

    ``ell`` goes from ``ell0`` to ``ell1`` between ``tau0`` and ``tau1`` with a smooth-step
    (zero rate at both ends) and is constant outside. ``tether.L`` is the reference length:
    the dimensionless groups are those of the tether at ell = 1, and m_A is the mass of A
    when the line is fully deployed (the line stored on the reel is added to it).
    Because the law is a function of tau, a model with the same (ell0, ell1, tau0, tau1)
    has the same reel-rate number Pi_v = L'/(W L) as the prototype at every instant.
    """

    def __init__(self, ell0: float, ell1: float, tau0: float, tau1: float):
        self.ell0, self.ell1, self.tau0, self.tau1 = ell0, ell1, tau0, tau1

    def __call__(self, tau: float):
        x = (tau - self.tau0) / (self.tau1 - self.tau0)
        if x <= 0.0:
            return self.ell0, 0.0
        if x >= 1.0:
            return self.ell1, 0.0
        d = self.ell1 - self.ell0
        return (self.ell0 + d * x * x * (3.0 - 2.0 * x),
                d * 6.0 * x * (1.0 - x) / (self.tau1 - self.tau0))


class TetherSystem:
    """Planar tether in an orbital or ground-testbed environment.

    State vector: s = [q (N x 2) flattened, q' (N x 2) flattened], N = n_seg + 1.
    An optional :class:`Reel` makes the deployed length a prescribed function of time.
    """

    def __init__(self, tether: Tether, env, reel: Reel | None = None):
        self.tether = tether
        self.env = env
        self.reel = reel
        self.m = tether.node_masses()
        self.N = tether.n_seg + 1
        if not isinstance(env, (Orbit, Table)):
            raise TypeError("env must be Orbit or Table")

    # ------------------------------------------------------------------ reel
    def deployed(self, t: float):
        """Deployed length and its rate at time t."""
        L = self.tether.L
        if self.reel is None:
            return L, 0.0
        ell, dell = self.reel(self.rate * t)
        return L * ell, L * self.rate * dell

    def masses(self, t: float = 0.0) -> np.ndarray:
        if self.reel is None:
            return self.m
        tet = self.tether
        Ld, _ = self.deployed(t)
        l0 = Ld / tet.n_seg
        m = np.full(self.N, tet.lam * l0)
        m[0] = tet.m_A + tet.lam * (tet.L - Ld) + 0.5 * tet.lam * l0
        m[-1] = tet.m_B + 0.5 * tet.lam * l0
        return m

    def _flux_force(self, r: np.ndarray, v: np.ndarray, Ld_dot: float) -> np.ndarray:
        """Momentum exchanged by the line material moving between nodes (see module doc)."""
        f = np.zeros_like(r)
        if Ld_dot == 0.0:
            return f
        W = self.rate
        vI = v.copy()  # inertial velocity: add the frame rotation W z x r
        vI[:, 0] -= W * r[:, 1]
        vI[:, 1] += W * r[:, 0]
        n = self.N - 1
        j = np.arange(1, self.N)
        q = self.tether.lam * Ld_dot * (n - j + 0.5) / n  # flow from node j-1 into node j
        if Ld_dot > 0.0:
            f[1:] += q[:, None] * (vI[:-1] - vI[1:])
        else:
            f[:-1] += (-q)[:, None] * (vI[1:] - vI[:-1])
        return f

    # ------------------------------------------------------------------ helpers
    def unpack(self, s):
        N = self.N
        q = s[: 2 * N].reshape(N, 2)
        v = s[2 * N :].reshape(N, 2)
        return q, v

    @staticmethod
    def pack(q, v):
        return np.concatenate([np.ravel(q), np.ravel(v)])

    def lift(self, q, v):
        """3-D position/velocity of the nodes (z = 0 in orbit)."""
        if isinstance(self.env, Table):
            px, py = self.env.grad_h(q[:, 0], q[:, 1])
            z = self.env.h(q[:, 0], q[:, 1])
            zd = px * v[:, 0] + py * v[:, 1]
            return (np.column_stack([q, z]), np.column_stack([v, zd]), px, py)
        return q, v, None, None

    # ------------------------------------------------------------------ dynamics
    def rhs(self, t, s):
        q, v = self.unpack(s)
        env = self.env
        Ld, Ld_dot = self.deployed(t)
        n = self.tether.n_seg
        m = self.masses(t)
        if isinstance(env, Orbit):
            F, _ = internal_forces(self.tether, q, v, Ld / n, Ld_dot / n)
            if self.reel is not None:
                F = F + self._flux_force(q, v, Ld_dot)
            a = F / m[:, None]
            W = env.Omega
            a[:, 0] += 3.0 * W**2 * q[:, 0] + 2.0 * W * v[:, 1]
            a[:, 1] += -2.0 * W * v[:, 0]
            return np.concatenate([np.ravel(v), np.ravel(a)])

        # rotating table with curved surface
        r3, v3, px, py = self.lift(q, v)
        F3, _ = internal_forces(self.tether, r3, v3, Ld / n, Ld_dot / n)
        if self.reel is not None:
            F3 = F3 + self._flux_force(r3, v3, Ld_dot)
        w, g = env.omega, env.g
        Qx = F3[:, 0] + F3[:, 2] * px
        Qy = F3[:, 1] + F3[:, 2] * py
        p2 = px**2 + py**2
        if env.mu > 0.0:
            Nn = m * g / np.sqrt(1.0 + p2)
            sp = np.sqrt(np.sum(v3**2, axis=1) + env.v_eps**2)
            f3 = -(env.mu * Nn / sp)[:, None] * v3
            Qx += f3[:, 0] + f3[:, 2] * px
            Qy += f3[:, 1] + f3[:, 2] * py
        qHq = -2.0 * env.cx * v[:, 0] ** 2 + 2.0 * env.cy * v[:, 1] ** 2
        bx = -px * qHq + 2.0 * w * v[:, 1] + w**2 * q[:, 0] - g * px + Qx / m
        by = -py * qHq - 2.0 * w * v[:, 0] + w**2 * q[:, 1] - g * py + Qy / m
        lam = (px * bx + py * by) / (1.0 + p2)  # Sherman-Morrison solve of (I + p p^T) a = b
        a = np.column_stack([bx - px * lam, by - py * lam])
        return np.concatenate([np.ravel(v), np.ravel(a)])

    # ------------------------------------------------------------------ diagnostics
    def jacobi(self, s) -> float:
        """Jacobi integral (conserved without damping/friction)."""
        q, v = self.unpack(s)
        m = self.m
        env = self.env
        if isinstance(env, Orbit):
            K = 0.5 * np.sum(m * np.sum(v**2, axis=1))
            V = -1.5 * env.Omega**2 * np.sum(m * q[:, 0] ** 2)
            return K + V + elastic_energy(self.tether, q)
        r3, v3, _, _ = self.lift(q, v)
        K = 0.5 * np.sum(m * np.sum(v3**2, axis=1))
        V = np.sum(m * (env.g * r3[:, 2] - 0.5 * env.omega**2 * np.sum(q**2, axis=1)))
        return K + V + elastic_energy(self.tether, r3)

    def tensions(self, s, t: float = 0.0) -> np.ndarray:
        q, v = self.unpack(s)
        r3, v3, _, _ = self.lift(q, v)
        Ld, Ld_dot = self.deployed(t)
        n = self.tether.n_seg
        _, _, eps, eps_dot = segment_kinematics(r3, v3, Ld / n, Ld_dot / n)
        return axial_tension(self.tether, eps, eps_dot)

    def with_tether(self, tether: Tether) -> "TetherSystem":
        return TetherSystem(tether, self.env, self.reel)

    def jac_sparsity(self):
        """Sparsity pattern of d(rhs)/ds (nodes couple to neighbours within two segments)."""
        from scipy.sparse import lil_matrix

        N = self.N
        M = lil_matrix((4 * N, 4 * N))
        for i in range(N):
            for c in range(2):
                M[2 * i + c, 2 * N + 2 * i + c] = 1
                for j in range(max(0, i - 2), min(N, i + 3)):
                    for c2 in range(2):
                        M[2 * N + 2 * i + c, 2 * j + c2] = 1
                        M[2 * N + 2 * i + c, 2 * N + 2 * j + c2] = 1
        return M.tocsr()

    @property
    def rate(self) -> float:
        """Reference angular rate (Omega in orbit, omega on the table)."""
        return self.env.Omega if isinstance(self.env, Orbit) else self.env.omega

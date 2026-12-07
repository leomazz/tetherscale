"""Dimensionless groups, scale factors and model design for tethers.

Governing groups for the planar tether in a gravity-gradient field (reference rate W):

    Pi_e  = EA / (lam W^2 L^2)      axial stiffness  (elastic wave speed / W L, squared)
    Pi_mA = m_A / (lam L)           end-mass ratios
    Pi_mB = m_B / (lam L)
    Pi_c  = CA W / EA               axial damping
    Pi_b  = EI / (lam W^2 L^4)      bending stiffness
    n_seg                           discretisation (kept equal in model and prototype)

Additional groups for the rotating saddle testbed:

    Pi_s  = W^2 L / g               slope / vertical-inertia distortion  (must be << 1)
    Pi_f  = mu g / (W^2 L)          friction / gravity-gradient force    (must be << 1)

With every Pi equal, model and prototype obey the same dimensionless equations in
tau = W t, X = x / L, T_hat = T / (lam W^2 L^2).

Note on the cross-section: EA and lam are both proportional to A for a homogeneous tether,
so A cancels in Pi_e (only E/rho matters). The diameter enters through Pi_b ~ (d/L)^2 and
through Pi_m once the end masses are fixed. Added bead mass decouples lam from rho A.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .params import G0, Table, Tether


def pi_groups(tether: Tether, W: float, table: Table | None = None) -> dict:
    lam, L = tether.lam, tether.L
    d = {
        "Pi_e": tether.EA / (lam * W**2 * L**2),
        "Pi_mA": tether.m_A / (lam * L),
        "Pi_mB": tether.m_B / (lam * L),
        "Pi_c": tether.CA * W / tether.EA,
        "Pi_b": tether.EI / (lam * W**2 * L**4),
        "n_seg": tether.n_seg,
    }
    if table is not None:
        d["Pi_s"] = W**2 * L / table.g
        d["Pi_f"] = table.mu * table.g / (W**2 * L)
    return d


def design_model(proto: Tether, W_p: float, L_m: float, W_m: float, lam_m: float,
                 distort: dict | None = None) -> Tether:
    """Model tether with all Pi groups equal to the prototype's (optionally distorted).

    ``distort`` maps a group name ('Pi_e', 'Pi_mA', 'Pi_mB', 'Pi_c', 'Pi_b') to a
    multiplicative distortion factor  Pi_model / Pi_proto.
    """
    P = pi_groups(proto, W_p)
    f = {k: 1.0 for k in ("Pi_e", "Pi_mA", "Pi_mB", "Pi_c", "Pi_b")}
    if distort:
        f.update(distort)
    EA = f["Pi_e"] * P["Pi_e"] * lam_m * W_m**2 * L_m**2
    return Tether(
        L=L_m,
        n_seg=proto.n_seg,
        EA=EA,
        lam=lam_m,
        m_A=f["Pi_mA"] * P["Pi_mA"] * lam_m * L_m,
        m_B=f["Pi_mB"] * P["Pi_mB"] * lam_m * L_m,
        CA=f["Pi_c"] * P["Pi_c"] * EA / W_m,
        EI=f["Pi_b"] * P["Pi_b"] * lam_m * W_m**2 * L_m**4,
    )


@dataclass(frozen=True)
class ScaleFactors:
    """beta_X = X_model / X_prototype for the main derived quantities."""

    length: float
    time: float
    mass: float
    velocity: float
    acceleration: float
    force: float
    axial_stiffness: float
    bending_stiffness: float
    specific_modulus_if_homogeneous: float

    @staticmethod
    def between(proto: Tether, W_p: float, model: Tether, W_m: float) -> "ScaleFactors":
        bL = model.L / proto.L
        bW = W_m / W_p
        bm = (model.lam * model.L) / (proto.lam * proto.L)
        return ScaleFactors(
            length=bL,
            time=1.0 / bW,
            mass=bm,
            velocity=bL * bW,
            acceleration=bL * bW**2,
            force=bm * bL * bW**2,
            axial_stiffness=model.EA / proto.EA,
            bending_stiffness=(model.EI / proto.EI) if proto.EI > 0 else float("nan"),
            specific_modulus_if_homogeneous=(bL * bW) ** 2,
        )


# --------------------------------------------------------------------------- materials
def circular_section(d: float):
    A = math.pi * d**2 / 4.0
    I = math.pi * d**4 / 64.0
    return A, I


def homogeneous_tether(L: float, n_seg: int, E: float, rho: float, d: float, m_A: float,
                       m_B: float, eta: float = 0.0, bending: bool = True) -> Tether:
    """Tether made of a single material with circular section of diameter ``d``.

    eta is a Kelvin-Voigt material viscosity [Pa s] (CA = eta A).
    """
    A, I = circular_section(d)
    return Tether(L=L, n_seg=n_seg, EA=E * A, lam=rho * A, m_A=m_A, m_B=m_B, CA=eta * A,
                  EI=(E * I if bending else 0.0))


def axial_damping_for_ratio(tether: Tether, zeta1: float) -> float:
    """CA giving damping ratio ``zeta1`` on the fundamental axial mode, approximated as the
    lighter end mass on a spring of stiffness EA/L (valid when the end masses dominate)."""
    m = min(tether.m_A, tether.m_B) + tether.lam * tether.L / 3.0
    w1 = math.sqrt(tether.EA / (tether.L * m))
    return 2.0 * zeta1 * tether.EA / w1


def saddle_design_window(L: float, mu: float, g: float = G0):
    """Bounds on the table rate: mu g / L << omega^2 << g / L. Returns (omega_min, omega_max)
    for which Pi_f = 1 and Pi_s = 1 respectively (use well inside the window)."""
    return math.sqrt(mu * g / L), math.sqrt(g / L)

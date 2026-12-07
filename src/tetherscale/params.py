"""Parameter containers for the tether, the orbital environment and the ground testbed.

All quantities are SI. The tether is discretised into ``n_seg`` straight segments joining
``n_seg + 1`` nodes (a "bead" or lumped-mass model). End bodies A and B are lumped into the
first and last node.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

G0 = 9.80665
MU_EARTH = 3.986004418e14
R_EARTH = 6.3781e6


@dataclass(frozen=True)
class Tether:
    """Planar tether with two end bodies.

    Attributes
    ----------
    L : unstretched length [m]
    n_seg : number of segments
    EA : axial stiffness [N]
    lam : linear mass density [kg/m] (includes any added bead mass)
    m_A, m_B : end-body masses [kg]
    CA : axial Kelvin-Voigt damping, T_d = CA * strain_rate [N s]
    EI : bending stiffness [N m^2] (0 disables bending)
    """

    L: float
    n_seg: int
    EA: float
    lam: float
    m_A: float
    m_B: float
    CA: float = 0.0
    EI: float = 0.0

    @property
    def l0(self) -> float:
        return self.L / self.n_seg

    @property
    def m_tether(self) -> float:
        return self.lam * self.L

    @property
    def m_total(self) -> float:
        return self.m_A + self.m_B + self.m_tether

    def node_masses(self) -> np.ndarray:
        m = np.full(self.n_seg + 1, self.lam * self.l0)
        m[0] = self.m_A + 0.5 * self.lam * self.l0
        m[-1] = self.m_B + 0.5 * self.lam * self.l0
        return m

    def with_(self, **kw) -> "Tether":
        return replace(self, **kw)


@dataclass(frozen=True)
class Orbit:
    """Circular reference orbit; motion is written in the local Hill (LVLH) frame.

    x is radial (outwards), y is along-track. Linearised gravity-gradient (Hill/CW) field.
    """

    Omega: float

    @staticmethod
    def circular(altitude: float, mu: float = MU_EARTH, R: float = R_EARTH) -> "Orbit":
        r = R + altitude
        return Orbit(Omega=math.sqrt(mu / r**3))


@dataclass(frozen=True)
class Table:
    """Rotating ground testbed with a curved floating surface z = h(x, y) = -cx x^2 + cy y^2.

    The surface is fixed to the table, which spins at ``omega`` about the vertical axis through
    the origin. Nodes slide on the surface (air bearings / air pucks). ``mu`` is a regularised
    Coulomb friction coefficient acting against the 3-D velocity relative to the table.
    """

    omega: float
    cx: float = 0.0
    cy: float = 0.0
    g: float = G0
    mu: float = 0.0
    v_eps: float = 1e-4

    @staticmethod
    def saddle(omega: float, g: float = G0, mu: float = 0.0, v_eps: float = 1e-4) -> "Table":
        """Surface that reproduces the Hill potential -3/2 omega^2 x^2 exactly.

        g h - (omega^2/2)(x^2 + y^2) = -(3/2) omega^2 x^2  ->  cx = omega^2/g, cy = omega^2/(2g)
        """
        return Table(omega=omega, cx=omega**2 / g, cy=omega**2 / (2.0 * g), g=g, mu=mu,
                     v_eps=v_eps)

    @staticmethod
    def flat(omega: float, g: float = G0, mu: float = 0.0, v_eps: float = 1e-4) -> "Table":
        return Table(omega=omega, cx=0.0, cy=0.0, g=g, mu=mu, v_eps=v_eps)

    def h(self, x, y):
        return -self.cx * x**2 + self.cy * y**2

    def grad_h(self, x, y):
        return -2.0 * self.cx * x, 2.0 * self.cy * y

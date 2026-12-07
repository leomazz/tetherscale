"""tetherscale - lumped-mass simulator and similarity tools for space tethers.

Planar tether dynamics in a circular-orbit Hill frame and on a rotating saddle-shaped
ground testbed, plus dimensionless groups and model design for scaled experiments.
"""
from .params import G0, MU_EARTH, R_EARTH, Orbit, Table, Tether
from .dynamics import Reel, TetherSystem, internal_forces, elastic_energy
from .simulate import (Result, capture, free_body, release, rms_deviation, simulate,
                       simulate_events,
                       straight_state)
from .similarity import (ScaleFactors, axial_damping_for_ratio, circular_section,
                         design_model, homogeneous_tether, pi_groups, saddle_design_window)

__version__ = "0.2.0"

__all__ = [
    "G0", "MU_EARTH", "R_EARTH", "Orbit", "Table", "Tether", "TetherSystem", "Reel",
    "capture", "simulate_events", "release", "free_body",
    "internal_forces", "elastic_energy", "Result", "simulate", "straight_state",
    "rms_deviation", "ScaleFactors", "axial_damping_for_ratio", "circular_section", "design_model", "homogeneous_tether",
    "pi_groups", "saddle_design_window",
]

import numpy as np
import pytest

from tetherscale import (Orbit, Table, Tether, TetherSystem, axial_damping_for_ratio,
                         design_model, homogeneous_tether, pi_groups, simulate, straight_state)

W_LEO = Orbit.circular(400e3).Omega


def soft_tether(EA=2e3, EI=0.0, n_seg=6, zeta=0.0):
    tet = Tether(L=1000.0, n_seg=n_seg, EA=EA, lam=0.01, m_A=50.0, m_B=5.0, EI=EI)
    return tet.with_(CA=axial_damping_for_ratio(tet, zeta)) if zeta > 0 else tet


def test_jacobi_conserved_in_orbit():
    # undamped: explicit reference integration; a fast "orbit" keeps the stiffness ratio low
    s = TetherSystem(soft_tether(EI=50.0), Orbit(0.05))
    y0 = straight_state(s, np.deg2rad(25))
    r = simulate(s, y0, n_orbits=1.0, n_out=201, method="DOP853", rtol=1e-11)
    J = r.jacobi()
    assert np.ptp(J) / np.abs(J).max() < 1e-7


def test_jacobi_conserved_on_saddle_table():
    w = 0.5
    tet = Tether(L=6.0, n_seg=6, EA=200.0, lam=0.05, m_A=1.0, m_B=0.3, EI=1e-3)
    s = TetherSystem(tet, Table.saddle(w))
    y0 = straight_state(s, np.deg2rad(25))
    r = simulate(s, y0, n_orbits=1.0, n_out=201, method="DOP853", rtol=1e-11)
    J = r.jacobi()
    assert np.ptp(J) / np.abs(J).max() < 1e-7


def test_inplane_libration_frequency_is_sqrt3():
    tet = soft_tether(EA=2e5, n_seg=4, zeta=0.05)
    s = TetherSystem(tet, Orbit(W_LEO))
    y0 = straight_state(s, np.deg2rad(2.0))
    r = simulate(s, y0, n_orbits=3.0, n_out=3001)
    th = r.libration()
    zc = np.where(np.diff(np.sign(th - th.mean())) != 0)[0]
    period = 2.0 * np.mean(np.diff(r.t[zc]))
    assert period == pytest.approx(2 * np.pi / (np.sqrt(3) * W_LEO), rel=1e-2)


def test_complete_similarity_collapses_orbit_runs():
    proto = homogeneous_tether(20e3, 6, 110e9, 975, 1e-3, 500.0, 50.0)
    proto = proto.with_(CA=1e-3 * proto.EA / W_LEO)
    model = design_model(proto, W_LEO, L_m=200.0, W_m=50 * W_LEO, lam_m=0.02)
    for k in ("Pi_e", "Pi_mA", "Pi_mB", "Pi_c", "Pi_b"):
        assert pi_groups(model, 50 * W_LEO)[k] == pytest.approx(pi_groups(proto, W_LEO)[k])
    sp = TetherSystem(proto, Orbit(W_LEO))
    sm = TetherSystem(model, Orbit(50 * W_LEO))
    rp = simulate(sp, straight_state(sp, np.deg2rad(20)), n_orbits=1.0, n_out=401)
    rm = simulate(sm, straight_state(sm, np.deg2rad(20)), n_orbits=1.0, n_out=401)
    assert np.max(np.abs(rp.nd_positions() - rm.nd_positions())) < 1e-6
    assert np.max(np.abs(rp.libration() - rm.libration())) < 1e-6


def test_small_slope_saddle_reproduces_hill():
    """With Pi_s -> 0 the exact table equations reduce to Hill's equations."""
    tet = Tether(L=1.0, n_seg=4, EA=50.0, lam=0.05, m_A=0.5, m_B=0.2)
    tet = tet.with_(CA=axial_damping_for_ratio(tet, 0.05))
    w = 0.05  # Pi_s = w^2 L / g ~ 2.5e-4
    ro = simulate(TetherSystem(tet, Orbit(w)), straight_state(TetherSystem(tet, Orbit(w)),
                  np.deg2rad(20)), n_orbits=1.0, n_out=201)
    st = TetherSystem(tet, Table.saddle(w))
    rt = simulate(st, straight_state(st, np.deg2rad(20)), n_orbits=1.0, n_out=201)
    err = np.max(np.abs(ro.libration() - rt.libration())) / np.deg2rad(20)
    assert err < 2e-3


def test_flat_table_has_no_restoring_torque():
    """On a flat rotating table the dumbbell has no restoring torque: only the small Coriolis
    coupling of the axial transient moves it, whereas the saddle librates by +-20 deg."""
    tet = Tether(L=1.0, n_seg=4, EA=50.0, lam=0.05, m_A=0.5, m_B=0.5)
    tet = tet.with_(CA=axial_damping_for_ratio(tet, 0.05))
    st = TetherSystem(tet, Table.flat(0.5))
    rt = simulate(st, straight_state(st, np.deg2rad(20)), n_orbits=0.5, n_out=101)
    ss = TetherSystem(tet, Table.saddle(0.5))
    rs = simulate(ss, straight_state(ss, np.deg2rad(20)), n_orbits=0.5, n_out=101)
    assert np.ptp(rt.libration()) < np.deg2rad(1.0)
    assert np.ptp(rs.libration()) > np.deg2rad(35.0)


# --------------------------------------------------------------------------- reel and capture
def test_reel_flux_conserves_momentum():
    """Flux forces plus the momentum carried by the mass change sum to zero (inertial)."""
    from tetherscale import Reel
    rng = np.random.default_rng(1)
    tet = Tether(L=2.0, n_seg=6, EA=1e3, lam=0.3, m_A=5.0, m_B=1.0)
    for ell_rate in (+1.0, -1.0):
        reel = Reel(0.5, 0.5 + 0.4 * ell_rate, 0.0, 1.0)
        s = TetherSystem(tet, Orbit(0.7), reel)
        t = 0.5 / 0.7
        Ld, Ldot = s.deployed(t)
        r = rng.normal(size=(7, 2)); v = rng.normal(size=(7, 2))
        f = s._flux_force(r, v, Ldot)
        eps = 1e-7
        mdot = (s.masses(t + eps) - s.masses(t - eps)) / (2 * eps)
        vI = v.copy(); vI[:, 0] -= 0.7 * r[:, 1]; vI[:, 1] += 0.7 * r[:, 0]
        assert np.allclose(f.sum(0) + (mdot[:, None] * vI).sum(0), 0.0, atol=1e-6)
        assert abs(mdot.sum()) < 1e-6


def test_deployment_matches_rigid_dumbbell():
    """Light, stiff line: theta'' + 2 (L'/L)(theta' + Omega) + 3 Omega^2 sin cos = 0."""
    from scipy.integrate import solve_ivp
    from tetherscale import Reel
    reel = Reel(0.25, 1.0, 0.0, 2 * np.pi)
    tet = Tether(L=1.0, n_seg=10, EA=1e3, lam=1e-2, m_A=10.0, m_B=1.0)
    tet = tet.with_(CA=2 * 0.05 * tet.EA / np.sqrt(tet.EA / tet.L))
    s = TetherSystem(tet, Orbit(1.0), reel)
    r = simulate(s, straight_state(s), n_orbits=1.5, n_out=301)

    def f(t, y):
        ell, dell = reel(t)
        return [y[1], -2 * dell / ell * (y[1] + 1) - 3 * np.sin(y[0]) * np.cos(y[0])]
    ref = solve_ivp(f, (0, r.t[-1]), [0.0, 0.0], t_eval=r.t, rtol=1e-11, atol=1e-12).y[0]
    assert np.degrees(np.abs(r.libration() - ref).max()) < 0.2
    assert np.degrees(ref.min()) < -15.0   # the manoeuvre is not trivial


def test_capture_conserves_momentum():
    from tetherscale import capture
    tet = Tether(L=1.0, n_seg=4, EA=1e3, lam=0.1, m_A=5.0, m_B=0.5)
    s = TetherSystem(tet, Orbit(1.0))
    y = straight_state(s, theta_dot0=0.1)
    s2, y2 = capture(s, y, 2.0, (0.1, 0.3))
    p1 = (s.m[:, None] * s.unpack(y)[1]).sum(0) + 2.0 * (s.unpack(y)[1][-1] + [0.1, 0.3])
    p2 = (s2.m[:, None] * s2.unpack(y2)[1]).sum(0)
    assert np.allclose(p1, p2) and np.isclose(s2.tether.m_B, 2.5)


def test_free_body_matches_clohessy_wiltshire():
    from tetherscale import free_body
    r = free_body(Orbit(1.0), [0.1, 0.0], [0.0, 0.0], 0.0, 1.0, scale=1.0, n_out=11)
    t, x, y = r.t, r.y[0], r.y[1]
    assert np.allclose(x, 0.1 * (4 - 3 * np.cos(t)), atol=1e-8)
    assert np.allclose(y, 0.6 * (np.sin(t) - t), atol=1e-8)


def test_release_keeps_velocity_and_reduces_mass():
    from tetherscale import release
    tet = Tether(L=1.0, n_seg=4, EA=1e3, lam=0.1, m_A=5.0, m_B=2.0)
    s = TetherSystem(tet, Orbit(1.0))
    y = straight_state(s, theta_dot0=0.3)
    s2, y2, (rp, vp) = release(s, y, 1.5)
    assert np.isclose(s2.tether.m_B, 0.5) and np.allclose(y, y2)
    q, v = s.unpack(y)
    assert np.allclose(rp, q[-1]) and np.allclose(vp, v[-1])

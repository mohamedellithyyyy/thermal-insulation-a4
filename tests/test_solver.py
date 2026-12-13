"""Алгоритм Томаса, геометрия, знаки, скачок на контакте, сравнение с эталоном."""
import numpy as np
import pytest

import config as cfg
from src.geometry import Design, build_system
from src.solver import Thomas, face_fluxes, interface_temperatures, simulate
from src.validation import HomogeneousAnalytic, Modal


@pytest.mark.parametrize("shape", [(50,), (50, 4)])
def test_thomas_matches_dense(shape):
    rng = np.random.default_rng(1)
    lo, up, rhs = rng.random(shape), rng.random(shape), rng.random(shape)
    diag = 3.0 + rng.random(shape)
    x = Thomas(lo, diag, up).solve(rhs)
    for j in range(shape[1] if len(shape) == 2 else 1):
        idx = (slice(None), j) if len(shape) == 2 else slice(None)
        A = np.diag(diag[idx]) + np.diag(lo[idx][1:], -1) + np.diag(up[idx][:-1], 1)
        np.testing.assert_allclose(x[idx], np.linalg.solve(A, rhs[idx]), rtol=1e-12)


@pytest.mark.parametrize("order", ["A", "B"])
def test_geometry_and_interface(order):
    d = Design(order=order, L1=0.006, n1=7, n2=11)
    s = build_system(d)
    i = s.i_face[0]
    first = d.L1 if order == "A" else d.L2
    assert s.dx[:i, 0].sum() == pytest.approx(first)
    assert s.dx[:, 0].sum() == pytest.approx(cfg.L_TOTAL)
    assert s.dx[s.k[:, 0] == cfg.K1, 0].sum() == pytest.approx(0.006)
    # контактное сопротивление входит только в одну грань
    R = 1.0 / s.G[i, 0]
    half = s.dx[:, 0] / (2 * s.k[:, 0])
    assert R == pytest.approx(half[i - 1] + half[i] + d.R_c)
    R_other = 1.0 / s.G[1:-1, 0] - (half[:-1] + half[1:])
    assert np.count_nonzero(np.abs(R_other) > 1e-12) == 1


@pytest.mark.parametrize("order", ["A", "B"])
def test_signs_and_contact_jump(order):
    d = Design(order=order)
    s = build_system(d)
    res = simulate(s, 1.0, "BE", t_end=100.0, until_cool=False)
    T = res.T_final[:, 0]
    q = face_fluxes(s, res.T_final, cfg.T_HOT, cfg.T_COLD)[:, 0]
    assert q[0] > 0 and q[-1] > 0      # тепло входит слева и уходит справа
    assert T[0] > cfg.T_INIT
    Tm, Tp, qi = interface_temperatures(s, T, cfg.T_HOT, cfg.T_COLD)
    assert Tm - Tp == pytest.approx(d.R_c * qi, rel=1e-10)
    assert qi > 0


def test_pulse_ends_exactly_at_300():
    res = simulate(build_system(Design()), 7.0, "CN", t_end=400.0, until_cool=False)
    assert np.any(np.isclose(res.t, 300.0, atol=1e-12))


def test_cooling_criterion_over_whole_wall():
    res = simulate(build_system(Design(L1=0.002, order="A")))
    assert res.t_cool[0] > cfg.T_PULSE
    assert res.max_excess[-1, 0] < cfg.COOL_TOL
    assert np.abs(res.T_final - cfg.T_INIT).max() < cfg.COOL_TOL
    assert abs(res.T_sR[-1, 0] - cfg.T_INIT) < cfg.COOL_TOL


def test_thomas_matches_lapack_and_modal():
    s = build_system(Design(L1=0.0066))
    a = simulate(s, store_field=True)
    b = simulate(s, store_field=True, linear_solver="banded")
    assert np.abs(a.field_t - b.field_t).max() < 1e-8
    assert a.peak()[0] == pytest.approx(Modal(Design(L1=0.0066)).peak()[0], abs=1e-3)


def test_homogeneous_against_analytic():
    exact = HomogeneousAnalytic()
    err = []
    for n in (10, 20, 40):
        d = Design(m2=Design().m1, R_c=0.0, n1=n, n2=n)
        s = build_system(d)
        res = simulate(s, 0.25, "CN-R", t_end=500.0, until_cool=False,
                       snapshot_times=(500.0,))
        err.append(np.abs(res.snapshots[500.0][:, 0] - exact.T(s.x[:, 0], 500.0)).max())
    assert err[2] < 0.01
    assert np.log2(err[0] / err[1]) == pytest.approx(2.0, abs=0.2)
    assert np.log2(err[1] / err[2]) == pytest.approx(2.0, abs=0.2)


@pytest.mark.parametrize("scheme,order", [("BE", 1), ("CN", 2), ("CN-R", 2)])
def test_temporal_order(scheme, order):
    d = Design(L1=0.0066)
    ref = Modal(d).field(1004.0)[0] + cfg.T_INIT
    err = []
    for dt in (1.0, 0.5):
        res = simulate(build_system(d), dt, scheme, t_end=1004.0, until_cool=False)
        err.append(np.abs(res.T_final[:, 0] - ref).max())
    if scheme == "CN":   # без сглаживания скачок портит асимптотику на крупных шагах
        assert err[1] < err[0]
    else:
        assert np.log2(err[0] / err[1]) == pytest.approx(order, abs=0.25)

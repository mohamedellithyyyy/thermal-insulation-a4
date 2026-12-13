"""Стационарный тепловой поток (только проверка, не модель расчёта)."""
import numpy as np
import pytest

import config as cfg
from src.geometry import Design, build_system, stationary_flux
from src.solver import face_fluxes, simulate


@pytest.mark.parametrize("order", ["A", "B"])
@pytest.mark.parametrize("R_c", [0.0, 0.02])
def test_stationary_flux(order, R_c):
    d = Design(order=order, L1=0.005, R_c=R_c)
    s = build_system(d)
    res = simulate(s, 20.0, "BE", t_pulse=None, t_end=40000.0, until_cool=False)
    q = face_fluxes(s, res.T_final, cfg.T_HOT, cfg.T_COLD)[:, 0]
    np.testing.assert_allclose(q, stationary_flux(d, cfg.T_HOT, cfg.T_COLD), rtol=1e-9)


def test_stationary_flux_order_invariant():
    a, b = (stationary_flux(Design(order=o, L1=0.007), 373, 293) for o in "AB")
    assert a == b

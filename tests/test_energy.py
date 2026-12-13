"""Сохранение энергии и физические границы."""
import numpy as np
import pytest

import config as cfg
from src.geometry import Design, build_system
from src.solver import simulate


@pytest.mark.parametrize("scheme", ["BE", "CN", "CN-R"])
def test_adiabatic_energy(scheme):
    s = build_system(Design(h_L=0.0, h_R=0.0))
    T0 = np.where(s.x[:, 0] < 0.01, 373.0, 293.0)
    res = simulate(s, 5.0, scheme, T0=T0, t_pulse=None, t_end=2000.0, until_cool=False)
    E = res.energy[:, 0]
    assert np.abs(E - E[0]).max() / E[0] < 1e-10


@pytest.mark.parametrize("scheme", ["BE", "CN", "CN-R"])
def test_balance_with_convection(scheme):
    res = simulate(build_system(Design()), 2.0, scheme)
    dE = res.energy[:, 0] - res.energy[0, 0]
    assert np.abs(dE - res.heat_in[:, 0]).max() / dE.max() < 1e-9


@pytest.mark.parametrize("order", ["A", "B"])
def test_maximum_principle_backward_euler(order):
    res = simulate(build_system(Design(order=order)), 100.0, "BE")
    assert res.T_min[0] >= cfg.T_INIT - 1e-9
    assert res.T_max[0] <= cfg.T_HOT + 1e-9

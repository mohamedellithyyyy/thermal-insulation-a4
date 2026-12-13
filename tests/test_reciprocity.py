"""Тепловая взаимность при h_L = h_R."""
import numpy as np
import pytest

from src.geometry import Design, build_system
from src.solver import simulate


def surface(order, h_L, h_R, n1=30, n2=50, dt=2.0, scheme="CN"):
    d = Design(order=order, L1=0.006, h_L=h_L, h_R=h_R, n1=n1, n2=n2)
    return simulate(build_system(d), dt, scheme, t_end=2000.0, until_cool=False).T_sR[:, 0]


@pytest.mark.parametrize("scheme", ["BE", "CN", "CN-R"])
def test_reciprocity_symmetric(scheme):
    a = surface("A", 10, 10, scheme=scheme)
    b = surface("B", 10, 10, scheme=scheme)
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)


def test_reciprocity_broken_for_unequal_h():
    assert np.abs(surface("A", 25, 10) - surface("B", 25, 10)).max() > 0.5


def test_non_mirrored_mesh_converges():
    diff = []
    for n, dt in ((8, 2.0), (16, 1.0), (32, 0.5)):
        a = surface("A", 10, 10, n1=n, n2=3 * n, dt=dt)
        b = surface("B", 10, 10, n1=3 * n, n2=n, dt=dt)
        diff.append(np.abs(a - b).max())
    assert diff[0] > 3 * diff[1] > 9 * diff[2]

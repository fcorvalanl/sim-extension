"""1.1.4 Validación del modelo energético contra Zeng et al. (2019)."""
import numpy as np
import pytest

from sim_extension.energy import (UAVParams, communication_power, dbm_to_w,
                                  propulsion_power, step_energy)

P = UAVParams()


def test_hover_power_matches_reference():
    assert P.P0 == pytest.approx(79.86, abs=0.05)
    assert P.Pi == pytest.approx(88.63, abs=0.05)
    assert propulsion_power(0.0, P) == pytest.approx(168.48, abs=0.05)


def test_minimum_power_is_not_hover():
    Vs = np.linspace(0, 30, 301)
    Ps = [propulsion_power(v, P) for v in Vs]
    assert 9.0 < Vs[int(np.argmin(Ps))] < 11.5
    assert min(Ps) < propulsion_power(0.0, P)


def test_power_grows_at_high_speed():
    assert propulsion_power(30, P) > propulsion_power(20, P) > propulsion_power(10, P)


def test_dbm_conversion():
    assert dbm_to_w(30) == pytest.approx(1.0)
    assert dbm_to_w(20) == pytest.approx(0.1)


def test_step_energy_uses_horizontal_displacement_only():
    E_hover, E_comm = step_energy([0, 0, 100], [0, 0, 99.5], 1.0, P)   # z se ignora
    assert E_hover == pytest.approx(P.P_hover)
    assert E_comm == pytest.approx(communication_power(P))
    E_move, _ = step_energy([0, 0], [10, 0], 1.0, P)
    assert E_move < E_hover          # 10 m/s consume menos que hover


def test_energy_scales_with_dt():
    E1, _ = step_energy([0, 0], [5, 0], 1.0, P)
    E2, _ = step_energy([0, 0], [10, 0], 2.0, P)   # misma velocidad
    assert E2 == pytest.approx(2 * E1)

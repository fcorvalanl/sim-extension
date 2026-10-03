"""1.1.4 Validación de la lectura del simulador y del orden de la consigna."""
import pytest

from sim_extension import adapter


def test_setpoint_order_is_vx_vy_vr_vz():
    sp = adapter.build_setpoint(1.0, 2.0, 0.0, -0.5)
    assert sp.tolist() == pytest.approx([1.0, 2.0, 0.0, -0.5])


def test_reads_state(fake_sim):
    fake_sim.reset()
    assert adapter.get_uav_xy(fake_sim).tolist() == [0.0, 0.0]
    assert adapter.get_uav_z(fake_sim) == pytest.approx(100.0)
    assert adapter.get_uav_velocity_xy(fake_sim).tolist() == [0.0, 0.0]
    assert adapter.get_receivers_xy(fake_sim).shape == (3, 2)
    assert adapter.get_scene_area(fake_sim) == (-100.0, 100.0, -100.0, 100.0)


def test_sinr_sorted_by_ue_id():
    info = {"ue_metrics": [{"ue_id": 1, "sinr_eff_db": 5.0},
                           {"ue_id": 0, "sinr_eff_db": 9.0}]}
    assert adapter.get_sinr_db(info).tolist() == [9.0, 5.0]


def test_missing_metrics_raises():
    with pytest.raises(RuntimeError):
        adapter.get_sinr_db({"ue_metrics": []})


def test_sim_kwargs(fake_scenario):
    kw = adapter.scenario_to_sim_kwargs(fake_scenario)
    assert kw["run_metrics"] is True
    assert kw["mode_set_vuelo"] == 6
    assert kw["drone_start"][2] == fake_scenario.altitude

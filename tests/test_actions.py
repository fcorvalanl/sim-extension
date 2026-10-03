"""1.1.4 Validación de las acciones: velocidad, altura fija y límites del área."""
import numpy as np
import pytest

from sim_extension.actions import AltitudeHold
from sim_extension.envs import make_env


def build(fake_sim, fake_scenario, action_mode="continuous"):
    return make_env(fake_scenario, reward="vector", action_mode=action_mode,
                    simulator=fake_sim)


def test_continuous_action_is_velocity(fake_sim, fake_scenario):
    env = build(fake_sim, fake_scenario)
    env.reset(seed=0)
    env.step(np.array([0.6, -0.5]))
    sp = fake_sim.last_setpoint
    assert sp[0] == pytest.approx(6.0) and sp[1] == pytest.approx(-5.0)
    assert sp[2] == 0.0                                  # sin giro


def test_diagonal_speed_limited(fake_sim, fake_scenario):
    env = build(fake_sim, fake_scenario)
    env.reset(seed=0)
    env.step(np.array([1.0, 1.0]))
    assert np.linalg.norm(fake_sim.last_setpoint[:2]) == pytest.approx(10.0)


def test_altitude_hold_compensates_sink(fake_sim, fake_scenario):
    env = build(fake_sim, fake_scenario)
    env.reset(seed=0)
    zs = []
    for t in range(60):
        env.step(np.array([1.0 if t % 30 < 15 else -1.0, 0.0]))   # ida y vuelta
        zs.append(fake_sim.dron_Realista.pos[2])
    # Mismo margen validado en el simulador real (error < 3 m a 10 m/s)
    assert max(abs(z - fake_scenario.altitude) for z in zs[5:]) < 2.5


def test_altitude_hold_sign():
    hold = AltitudeHold(altitude=100.0, dt=1.0)
    assert hold(95.0) > 0 and AltitudeHold(100.0, 1.0)(105.0) < 0


def test_stays_inside_area(fake_sim, fake_scenario):
    env = build(fake_sim, fake_scenario)
    env.reset(seed=0)
    xs = []
    for _ in range(80):
        env.step(np.array([1.0, 1.0]))
        xs.append(fake_sim.dron_Realista.pos[:2].copy())
    x, y = np.max(xs, axis=0)
    assert x <= 100.0 + 2.0 and y <= 100.0 + 2.0       # margen por inercia


def test_discrete_actions(fake_sim, fake_scenario):
    env = build(fake_sim, fake_scenario, action_mode="discrete")
    assert env.action_space.n == 17                      # quieto + 8 x 2 niveles
    env.reset(seed=0)
    env.step(0)
    assert fake_sim.last_setpoint[:2] == pytest.approx([0.0, 0.0])
    env.step(2)                                          # diagonal, 50 %
    assert np.linalg.norm(fake_sim.last_setpoint[:2]) == pytest.approx(5.0)
    env.step(9)                                          # +x, 100 %
    assert fake_sim.last_setpoint[0] == pytest.approx(10.0)


def test_altitude_hold_reset(fake_sim, fake_scenario):
    env = build(fake_sim, fake_scenario)
    env.reset(seed=0)
    for _ in range(10):
        env.step(np.array([1.0, 0.0]))
    env.reset(seed=0)
    env.step(np.zeros(2))                                # integral reiniciada
    assert abs(fake_sim.last_setpoint[3]) < 1e-9

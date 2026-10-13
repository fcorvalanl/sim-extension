"""1.1.4 Validación de la pila completa (observación y recompensas) con el simulador ficticio."""
import numpy as np
import pytest

from sim_extension.energy import UAVParams
from sim_extension.envs import make_env

P_HOVER = UAVParams().P_hover


def build(fake_sim, fake_scenario, reward="vector", action_mode="continuous"):
    return make_env(fake_scenario, reward=reward, action_mode=action_mode,
                    simulator=fake_sim)


def test_observation_shape(fake_sim, fake_scenario):
    env = build(fake_sim, fake_scenario)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (4 + 3 * 3,)
    obs, *_ = env.step(np.array([1.0, 0.0]))
    assert np.all(np.isfinite(obs))
    assert obs[2] == pytest.approx(0.5)          # velocidad x normalizada (5 m/s / 10)


def test_vector_reward_contract(fake_sim, fake_scenario):
    env = build(fake_sim, fake_scenario)
    assert env.unwrapped.reward_dim == 2
    assert env.unwrapped.reward_space.shape == (2,)
    env.reset(seed=0)
    _, r, _, _, info = env.step(np.zeros(2))     # hover
    assert r.shape == (2,) and r.dtype == np.float32
    assert r[0] == pytest.approx(info["SE"])
    assert info["E_prop"] == pytest.approx(P_HOVER)
    assert r[1] == pytest.approx(-info["E_total"] / P_HOVER)


def test_scalar_reward(fake_sim, fake_scenario):
    env = build(fake_sim, fake_scenario, reward="scalar")
    env.reset(seed=0)
    _, r, _, _, info = env.step(np.array([0.5, 0.0]))
    assert isinstance(r, float)
    assert r == pytest.approx(info["SE"] / (info["E_total"] / P_HOVER))


def test_moving_is_cheaper_than_hover(fake_sim, fake_scenario):
    env = build(fake_sim, fake_scenario)
    env.reset(seed=0)
    r_hover = env.step(np.zeros(2))[1]
    for _ in range(3):                           # acelerar hasta ~9 m/s
        r_move = env.step(np.array([1.0, 0.0]))[1]
    assert r_move[1] > r_hover[1]


def test_comm_power_from_scenario(fake_sim, fake_scenario):
    env = build(fake_sim, fake_scenario)
    env.reset(seed=0)
    info = env.step(np.zeros(2))[-1]
    assert info["E_comm"] == pytest.approx(6.8 + 4.0 * 0.1)   # EARTH, celda pico, 20 dBm = 0,1 W -> 7,2 J por paso de 1 s           ====> EXPLICAR MEJOR


def test_invalid_modes(fake_sim, fake_scenario):
    with pytest.raises(ValueError):
        build(fake_sim, fake_scenario, action_mode="mixto")
    with pytest.raises(ValueError):
        build(fake_sim, fake_scenario, reward="otro")

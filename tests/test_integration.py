"""1.1.4 Prueba de ejecución con Environment-drones real (lenta: Sionna RT).
Se omite si el simulador no está instalado. Ejecutar: pytest tests/test_integration.py -s"""
import numpy as np
import pytest

pytest.importorskip("env.environment.gymnasium_env")

from sim_extension.envs import make_env

N_STEPS = 5


@pytest.mark.parametrize("reward,action_mode", [("vector", "continuous"),
                                                ("scalar", "discrete")])
def test_urban_episode_runs(reward, action_mode):
    env = make_env("urban", reward=reward, action_mode=action_mode)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    for _ in range(N_STEPS):
        obs, r, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.all(np.isfinite(obs)) and np.all(np.isfinite(r))
        assert info["E_total"] > 0 and info["SE"] >= 0
        z = env.unwrapped.dron_Realista.get_pose()[0][2]
        print(f"SE={info['SE']:.2f} bps/Hz | E={info['E_total']:.1f} J | "
              f"v={info['speed']:.2f} m/s | z={z:.1f} m | term={terminated}")
        assert not terminated, "Colisión a altura fija: revisar la altura del escenario"
    env.close()


def test_se_matches_simulator_shannon():
    """La SE calculada desde sinr_eff_db debe coincidir con se_shannon del simulador."""
    env = make_env("urban", reward="vector")
    env.reset(seed=0)
    info = env.step(np.zeros(2))[-1]
    sim_se = [m["se_shannon"] for m in sorted(info["ue_metrics"], key=lambda m: m["ue_id"])]
    assert info["SE_per_rx"] == pytest.approx(sim_se, rel=1e-3)
    env.close()

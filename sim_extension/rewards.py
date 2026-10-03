"""
1.1.3 Interfaces de recompensa escalar y vectorial (MO-Gymnasium).

  MetricsWrapper      calcula energía y SE; las deja en `info`
  ScalarRewardWrapper SE / (E/E_ref)      -> DQN, PPO (Stable-Baselines3)
  VectorRewardWrapper [SE, -E/E_ref]      -> Envelope, PGMORL (MORL-Baselines)
"""
import gymnasium as gym
import numpy as np

from . import energy, spectral


class MetricsWrapper(gym.Wrapper):
    """Agrega a info: E_prop, E_comm, E_total [J], SE [bps/Hz], SE_per_rx,
    speed [m/s] y sim_reward (recompensa original, que se descarta)."""

    def __init__(self, env, iface, dt, params, criterion="mean", sinr_min_db=None):
        super().__init__(env)
        self.iface, self.dt, self.params = iface, dt, params
        self.criterion, self.sinr_min_db = criterion, sinr_min_db
        self._prev_xy = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_xy = self.iface.get_uav_xy(self.env.unwrapped)
        n = len(self.iface.get_receivers_xy(self.env.unwrapped))
        info = dict(info, SE_per_rx=np.zeros(n))
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        xy = self.iface.get_uav_xy(self.env.unwrapped)
        E_prop, E_comm = energy.step_energy(self._prev_xy, xy, self.dt, self.params)
        speed = float(np.linalg.norm(xy - self._prev_xy)) / self.dt
        self._prev_xy = xy
        se_rx = spectral.spectral_efficiency_db(self.iface.get_sinr_db(info),
                                                self.sinr_min_db)
        info = dict(info)
        info.update(E_prop=E_prop, E_comm=E_comm, E_total=E_prop + E_comm,
                    SE=spectral.aggregate(se_rx, self.criterion), SE_per_rx=se_rx,
                    speed=speed, sim_reward=reward)
        return obs, reward, terminated, truncated, info


class ScalarRewardWrapper(gym.Wrapper):
    """Recompensa escalar: SE / (E_total / E_ref)."""

    def __init__(self, env, E_ref: float):
        super().__init__(env)
        self.E_ref = E_ref

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        reward = info["SE"] / (info["E_total"] / self.E_ref)
        return obs, float(reward), terminated, truncated, info


class VectorRewardWrapper(gym.Wrapper):
    """Recompensa vectorial no escalarizada: [SE, -E_total / E_ref].
    Expone reward_space y reward_dim como exige MO-Gymnasium."""

    def __init__(self, env, E_ref: float):
        super().__init__(env)
        self.E_ref = E_ref
        self.reward_dim = 2
        self.reward_space = gym.spaces.Box(
            low=np.array([0.0, -np.inf], dtype=np.float32),
            high=np.array([np.inf, 0.0], dtype=np.float32), dtype=np.float32)
        self.env.unwrapped.reward_space = self.reward_space
        self.env.unwrapped.reward_dim = self.reward_dim

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        vec = np.array([info["SE"], -info["E_total"] / self.E_ref], dtype=np.float32)
        return obs, vec, terminated, truncated, info

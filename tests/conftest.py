"""Simulador ficticio que imita la API de DroneEnv en modo 6, para probar sin Sionna."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from sim_extension.scenarios import Scenario

AREA = (-100.0, 100.0, -100.0, 100.0)
ALTITUDE = 100.0


class _Drone:
    """Dinámica simplificada del modo 6: la velocidad horizontal tiende a la
    comandada y el dron pierde altura al avanzar (como el simulador real)."""
    def __init__(self, gain=0.5, sink=0.2):
        self.gain, self.sink = gain, sink
        self.pos = np.array([0.0, 0.0, ALTITUDE])
        self.vel = np.zeros(3)

    def get_pose(self):
        return self.pos.copy(), np.array([0.0, 0.0, 0.05])

    def get_velocity(self):
        return self.vel.copy()

    def apply(self, sp, dt):
        vx, vy, _, vz = sp
        self.vel[:2] += self.gain * (np.array([vx, vy]) - self.vel[:2])
        self.vel[2] = vz - self.sink * np.linalg.norm(self.vel[:2])
        self.pos = self.pos + self.vel * dt


class FakeDroneEnv(gym.Env):
    def __init__(self, n_rx=3, gain=0.5, sink=0.2):
        self.n_rx, self.gain, self.sink = n_rx, gain, sink
        self.action_space = gym.spaces.Box(-5, 5, (3,), np.float32)       # como el real
        self.observation_space = gym.spaces.Box(-1e9, 1e9, (13,), np.float32)
        self.rt = SimpleNamespace(scene_bounds_xyz=lambda: (
            np.array([AREA[0], AREA[2], 0.0]), np.array([AREA[1], AREA[3], 50.0])))
        self.last_setpoint = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.dron_Realista = _Drone(self.gain, self.sink)
        self.receptores = [SimpleNamespace(x=10.0 * (i + 1), y=0.0, z=1.5)
                           for i in range(self.n_rx)]
        # Igual que el simulador real, las posiciones actuales están en rt.rx_list
        self.rt.rx_list = [SimpleNamespace(position=[r.x, r.y, r.z]) for r in self.receptores]
        return self.dron_Realista.pos.astype(np.float32), {}

    def step(self, action):
        sp = np.asarray(action, float).reshape(4)       # igual que step_move
        self.last_setpoint = sp
        self.dron_Realista.apply(sp, dt=1.0)
        ue = [{"ue_id": i, "sinr_eff_db": 10.0 * i} for i in reversed(range(self.n_rx))]
        return self.dron_Realista.pos.astype(np.float32), 1.0, False, False, {"ue_metrics": ue}


@pytest.fixture
def fake_sim():
    return FakeDroneEnv()


@pytest.fixture
def fake_scenario():
    return Scenario(name="test", scene_name="fake", altitude=ALTITUDE, area=AREA,
                    num_receivers=3, dt=1.0, v_max=10.0)

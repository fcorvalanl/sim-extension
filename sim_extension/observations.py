"""
1.2 Observación del agente.

El simulador solo entrega la posición del dron, y declara un espacio de 13
dimensiones que no coincide. Este wrapper la reemplaza por:

  [ posición del dron (2),
    velocidad del dron (2),
    posición relativa de cada receptor respecto del dron (2N),
    SE de cada receptor en el paso anterior (N) ]

La velocidad es necesaria porque el dron tiene inercia: la misma acción
produce efectos distintos según cuán rápido vaya.
Normalización: posiciones por la mitad del lado mayor del área, velocidad
por v_max, SE por se_scale.
"""
import gymnasium as gym
import numpy as np


class ReceiverObservation(gym.Wrapper):
    def __init__(self, env, iface, area, n_receivers, v_max, se_scale=10.0):
        super().__init__(env)
        self.iface, self.n = iface, n_receivers
        self.v_max, self.se_scale = v_max, se_scale
        x_min, x_max, y_min, y_max = area
        self.center = np.array([(x_min + x_max) / 2, (y_min + y_max) / 2])
        self.scale = max(x_max - x_min, y_max - y_min) / 2
        dim = 4 + 3 * n_receivers
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(dim,),
                                                dtype=np.float32)

    def _build(self, info):
        u = self.env.unwrapped
        uav = self.iface.get_uav_xy(u)
        vel = self.iface.get_uav_velocity_xy(u) / self.v_max
        rel = (self.iface.get_receivers_xy(u) - uav) / self.scale
        se = np.asarray(info.get("SE_per_rx", np.zeros(self.n)), float) / self.se_scale
        return np.concatenate([(uav - self.center) / self.scale, vel,
                               rel.ravel(), se]).astype(np.float32)

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        return self._build(info), info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        return self._build(info), reward, terminated, truncated, info

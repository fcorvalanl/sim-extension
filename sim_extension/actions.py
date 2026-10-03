"""
1.2 Acciones del agente a altura fija.

El simulador se usa en modo 6: recibe una velocidad [vx, vy, vr, vz] en el
marco del mundo. El agente decide solo la velocidad horizontal; el wrapper:

  - limita la rapidez a v_max,
  - mantiene la altura fija con un control PI de la velocidad vertical
    (en modo 6 el dron pierde altura al avanzar si vz = 0),
  - frena antes de los bordes del área de servicio,
  - fija la velocidad de giro en cero.

  VelocityAction  continua: a en [-1, 1]^2 -> velocidad a * v_max   (PPO, PGMORL)
  DiscreteAction  quieto + 8 direcciones x niveles de rapidez       (DQN, Envelope)

La consigna es una velocidad deseada; el dron tarda unos segundos en
alcanzarla. La energía se calcula con el desplazamiento REAL (MetricsWrapper).
"""
import gymnasium as gym
import numpy as np


class AltitudeHold:
    """Control PI de la velocidad vertical para mantener la altura fija.
    Ganancias validadas en el simulador: error < 3 m a 10 m/s."""

    def __init__(self, altitude, dt, kp=1.0, ki=0.3, vz_max=3.0, i_max=20.0):
        self.altitude, self.dt = altitude, dt
        self.kp, self.ki, self.vz_max, self.i_max = kp, ki, vz_max, i_max
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0

    def __call__(self, z):
        error = self.altitude - z
        self.integral = float(np.clip(self.integral + error * self.dt,
                                      -self.i_max, self.i_max))
        return float(np.clip(self.kp * error + self.ki * self.integral,
                             -self.vz_max, self.vz_max))


class VelocityAction(gym.Wrapper):
    def __init__(self, env, iface, altitude, v_max, dt, area, a_brake=1.5):
        super().__init__(env)
        self.iface, self.v_max, self.a_brake, self.dt = iface, v_max, a_brake, dt
        self.x_min, self.x_max, self.y_min, self.y_max = area
        self.hold = AltitudeHold(altitude, dt)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def reset(self, **kwargs):
        self.hold.reset()
        return self.env.reset(**kwargs)

    def _limit_to_area(self, v, xy, vel):
        """Limita la velocidad hacia cada borde para que el dron alcance a frenar:
        v <= sqrt(2 * a_brake * d), con d medida desde la posición prevista al
        final del paso (el dron tarda en responder). Si el dron quedó fuera
        del área, lo devuelve hacia adentro."""
        pred = xy + vel * self.dt

        def axis(vi, p, lo, hi):
            if p > hi:
                return -min(self.v_max, p - hi)
            if p < lo:
                return min(self.v_max, lo - p)
            return float(np.clip(vi, -np.sqrt(2 * self.a_brake * (p - lo)),
                                 np.sqrt(2 * self.a_brake * (hi - p))))

        return (axis(v[0], pred[0], self.x_min, self.x_max),
                axis(v[1], pred[1], self.y_min, self.y_max))

    def to_setpoint(self, action):
        a = np.clip(np.asarray(action, float).reshape(2), -1.0, 1.0)
        v = a * self.v_max
        speed = np.linalg.norm(v)
        if speed > self.v_max:                       # diagonales: misma rapidez máxima
            v = v * self.v_max / speed
        u = self.env.unwrapped
        vx, vy = self._limit_to_area(v, self.iface.get_uav_xy(u),
                                     self.iface.get_uav_velocity_xy(u))
        vz = self.hold(self.iface.get_uav_z(u))
        return self.iface.build_setpoint(vx, vy, 0.0, vz)

    def step(self, action):
        return self.env.step(self.to_setpoint(action))


class DiscreteAction(gym.Wrapper):
    """Acción 0 = quieto; luego 8 direcciones por cada nivel de rapidez
    (fracciones de v_max). Con levels=(0.5, 1.0) hay 17 acciones. Varios
    niveles permiten elegir rapideces intermedias, clave para la energía."""
    DIRECTIONS = np.array([[1, 0], [1, 1], [0, 1], [-1, 1],
                           [-1, 0], [-1, -1], [0, -1], [1, -1]], dtype=float)

    def __init__(self, env, levels=(0.5, 1.0)):
        super().__init__(env)
        unit = self.DIRECTIONS / np.linalg.norm(self.DIRECTIONS, axis=1, keepdims=True)
        self.vectors = np.vstack([np.zeros((1, 2))] + [lv * unit for lv in levels])
        self.action_space = gym.spaces.Discrete(len(self.vectors))

    def step(self, action):
        return self.env.step(self.vectors[int(action)])

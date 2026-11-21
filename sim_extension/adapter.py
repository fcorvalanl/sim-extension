"""
Conexión con Environment-drones (env/environment/gymnasium_env.py: DroneEnv).

Es el ÚNICO módulo que conoce la API del simulador. Datos confirmados:
  - Modo de vuelo 6: consigna de VELOCIDAD en el marco del mundo
    [vx, vy, vr, vz] (m/s, rad/s; z positivo hacia arriba). Alcanza ~10 m/s.
    (El modo 7, de posición, limita la rapidez a ~2 m/s; el modo 4 no
    mantiene la altura a alta velocidad.)
  - Posición y orientación: dron_Realista.get_pose() -> (pos, rpy).
  - Velocidad: dron_Realista.get_velocity() -> [vx, vy, vz].
  - Receptores: lista `receptores` de objetos con atributos x, y, z.
  - Métricas por receptor: info["ue_metrics"] (solo con run_metrics=True).
  - Límites de la escena: rt.scene_bounds_xyz() -> (pmin, pmax).
  - Colisión: el simulador termina el episodio (terminated=True).
"""
import numpy as np

FLIGHT_MODE = 6   # consigna de velocidad [vx, vy, vr, vz]


def _configure_tensorflow():
    """Evita que TensorFlow (Sionna) reserve toda la GPU, para dejar
    memoria a PyTorch (Stable-Baselines3 y MORL-Baselines)."""
    try:
        import tensorflow as tf
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
    except (ImportError, RuntimeError, ValueError):
        pass   # TensorFlow ya inicializado o sin GPU: se mantiene su configuración


def scenario_to_sim_kwargs(sc):
    """Traduce un Scenario (scenarios.py) a argumentos del constructor de DroneEnv."""
    return dict(
        scene_name=sc.scene_name,
        num_agents=sc.num_receivers,
        step_durations=sc.dt,
        max_steps=sc.max_steps,
        frequency_mhz=sc.frequency_mhz,
        tx_power_dbm=sc.tx_power_dbm,
        bandwidth_hz=sc.bandwidth_hz,
        drone_start=(sc.start_xy[0], sc.start_xy[1], sc.altitude),
        rx_positions=sc.rx_positions,
        rx_goals=sc.rx_goals,
        run_metrics=True,              # sin esto no hay SINR por receptor
        mode_set_vuelo=FLIGHT_MODE,
    )


def make_simulator(sc):
    """Crea el DroneEnv original con los parámetros de un escenario."""
    # El simulador debe importarse ANTES de TensorFlow: si no, TensorFlow
    # no encuentra las librerías de CUDA y no usa la GPU.
    from env.environment.gymnasium_env import DroneEnv
    _configure_tensorflow()
    return DroneEnv(**scenario_to_sim_kwargs(sc))


# ------------------------- lectura del estado -------------------------------
def get_uav_xy(u):
    """Posición horizontal del dron [m]."""
    pos, _ = u.dron_Realista.get_pose()
    return np.asarray(pos, float)[:2]


def get_uav_z(u):
    """Altura del dron [m]."""
    pos, _ = u.dron_Realista.get_pose()
    return float(np.asarray(pos, float)[2])


def get_uav_velocity_xy(u):
    """Velocidad horizontal del dron [m/s]."""
    return np.asarray(u.dron_Realista.get_velocity(), float)[:2]


def get_receivers_xy(u):
    """Posiciones horizontales ACTUALES de los receptores [m], forma (N, 2).
    La movilidad del simulador escribe las posiciones en los receptores de
    Sionna (rt.rx_list). Los objetos de receptores conservan solo la
    posición inicial del episodio, así que no son adecuadas para la observación."""
    return np.array([np.asarray(rx.position, dtype=float).ravel()[:2]
                     for rx in u.rt.rx_list])


def get_sinr_db(info):
    """SINR efectiva por receptor [dB], ordenada por ue_id."""
    ue = info.get("ue_metrics")
    if not ue:
        raise RuntimeError("info['ue_metrics'] está vacío: el simulador debe "
                           "crearse con run_metrics=True.")
    ue = sorted(ue, key=lambda m: m["ue_id"])
    return np.array([m["sinr_eff_db"] for m in ue], dtype=float)


def get_scene_area(u):
    """Límites horizontales de la escena: (x_min, x_max, y_min, y_max) [m]."""
    pmin, pmax = u.rt.scene_bounds_xyz()
    return float(pmin[0]), float(pmax[0]), float(pmin[1]), float(pmax[1])


def build_setpoint(vx, vy, vr, vz):
    """Consigna del modo 6 en el orden que espera el simulador: [vx, vy, vr, vz]."""
    return np.array([vx, vy, vr, vz], dtype=np.float32)

def get_tx_power_dbm(env):
    """Potencia total de transmisión que usa el trazador de rayos [dBm].
     
        DroneEnv acepta tx_power_dbm, pero no lo pasa al trazador (línea comentada
        en gymnasium_env.py), el trazador usa su propio valor (20 dBm por defecto).
        """
    rt = getattr(env.unwrapped, "rt", None)
    if hasattr(rt, "_total_tx_power_dbm"):
        return float(rt._total_tx_power_dbm())
    if hasattr(rt, "tx_power_dbm_total"):
        return float(rt.tx_power_dbm_total)
    return None
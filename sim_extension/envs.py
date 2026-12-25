"""
Construcción de los entornos.

Pila de wrappers (de abajo hacia arriba):
  DroneEnv -> [ReceiverRoutes] -> JitCacheFlush -> MetricsWrapper -> ReceiverObservation
           -> VelocityAction -> [DiscreteAction]
           -> ScalarRewardWrapper | VectorRewardWrapper
"""
from dataclasses import replace
from pathlib import Path

from . import adapter
from .actions import DiscreteAction, VelocityAction
from .energy import UAVParams, dbm_to_w
from .maintenance import JitCacheFlush
from .observations import ReceiverObservation
from .rewards import MetricsWrapper, ScalarRewardWrapper, VectorRewardWrapper
from .scenarios import get_scenario

# Criterio de agregación de SE usado en TODOS los experimentos (1.1.2)
SE_CRITERION = "mean"
SINR_MIN_DB = None      # umbral de servicio; None = sin umbral

# Cada cuántos pasos se vacían las cachés de Dr.Jit (ver maintenance.py).
# El vaciado evita la fuga de memoria del anexo A.5, pero obliga a recompilar
# los kernels (incluidos los de OptiX). Con 25 pasos, un paso tardaba en promedio
# 6,2 s en el clúster; con 100, 2,1 s, igual que sin vaciar (step_profile.py,
# 03-12-2026). No cambia ningún resultado: solo cuándo se compila.
JIT_FLUSH_EVERY = 100


def make_env(scenario="urban", reward="scalar", action_mode="continuous",
             criterion=SE_CRITERION, sinr_min_db=SINR_MIN_DB,
             params=None, iface=adapter, simulator=None, max_steps=None,
             render_mode=None):
    """
    reward:      'scalar' (DQN, PPO) o 'vector' (Envelope, PGMORL)
    action_mode: 'continuous' (PPO, PGMORL) o 'discrete' (DQN, Envelope)
    max_steps:   reemplaza los pasos por episodio del escenario (solo pruebas rápidas)
    render_mode: se acepta por compatibilidad con morl-baselines, que lo pide al
                 crear entornos, pero se ignora: renderizar cada paso es muy
                 costoso y no se usa.
    iface, simulator: solo para pruebas (simulador ficticio).
    """
    sc = get_scenario(scenario) if isinstance(scenario, str) else scenario
    if max_steps is not None:
        sc = replace(sc, max_steps=max_steps)
    env = simulator if simulator is not None else adapter.make_simulator(sc)

    # La energía de comunicación usa la potencia que usa REALMENTE el trazador de
    # rayos, no la del escenario: DroneEnv recibe tx_power_dbm pero no se la pasa
    # al trazador (la línea está comentada en gymnasium_env.py), que usa la suya.
    # Así la SINR y la energía describen siempre el mismo transmisor.
    tx_dbm = iface.get_tx_power_dbm(env) if hasattr(iface, "get_tx_power_dbm") else None
    if tx_dbm is None:                      # simulador ficticio de las pruebas (sin trazador)
        tx_dbm = sc.tx_power_dbm
    elif abs(tx_dbm - sc.tx_power_dbm) > 1e-6:
        import warnings
        warnings.warn(f"El trazador transmite con {tx_dbm:.1f} dBm y el escenario "
                      f"declara {sc.tx_power_dbm:.1f} dBm; se usa {tx_dbm:.1f} dBm.")
    params = replace(params or UAVParams(), P_tx=dbm_to_w(tx_dbm))
    area = sc.area or iface.get_scene_area(env.unwrapped)

    if sc.mobility == "safe_zone":
        # Zona de seguridad común por episodio; rutas que rodean los edificios (safe_zone.py)
        from .safe_zone import Footprints, SafeZoneMobility
        env = SafeZoneMobility(env, iface, sc.num_receivers,
                               Footprints(Path(sc.scene_dir) / "footprints.json"))
    elif sc.mobility != "default":
        # Rutas por la red peatonal (movilidad normal o evacuación), ver mobility.py
        from .mobility import PedestrianNetwork, ReceiverRoutes, SafeZones
        d = Path(sc.scene_dir)
        zones = SafeZones(d / "safe_zones_local.json") if sc.mobility == "evacuation" else None
        env = ReceiverRoutes(env, iface, sc.mobility, sc.num_receivers,
                             PedestrianNetwork(d / "walk_network.json"), zones)
    env = JitCacheFlush(env, every=JIT_FLUSH_EVERY)
    env = MetricsWrapper(env, iface, sc.dt, params, criterion, sinr_min_db)
    env = ReceiverObservation(env, iface, area, sc.num_receivers, sc.v_max)
    env = VelocityAction(env, iface, sc.altitude, sc.v_max, sc.dt, area)
    if action_mode == "discrete":
        env = DiscreteAction(env)
    elif action_mode != "continuous":
        raise ValueError("action_mode debe ser 'continuous' o 'discrete'")

    E_ref = params.P_hover * sc.dt          # energía de hover en un paso
    if reward == "scalar":
        return ScalarRewardWrapper(env, E_ref)
    if reward == "vector":
        return VectorRewardWrapper(env, E_ref)
    raise ValueError("reward debe ser 'scalar' o 'vector'")

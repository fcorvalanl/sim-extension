"""
Prueba de humo con el simulador real: pocos pasos de la pila completa.
Ejecutar: python scripts/smoke_test.py [continuous|discrete]
Ejemplo: python scripts/smoke_test.py continuous simple_street_canyon
"""
import sys

import numpy as np

from sim_extension import adapter
from sim_extension.envs import make_env

mode = sys.argv[1] if len(sys.argv) > 1 else "continuous"
scenario = sys.argv[2] if len(sys.argv) > 2 else "urban"
env = make_env(scenario, reward="vector", action_mode=mode)
obs, _ = env.reset(seed=0)
print(f"Observación: {obs.shape} | Acciones: {env.action_space}")
for t in range(15):
    obs, r, terminated, truncated, info = env.step(env.action_space.sample())
    print(f"t={t:2d} r={np.round(r, 3)} SE={info['SE']:.2f} "
          f"E_prop={info['E_prop']:6.1f} J v={info['speed']:5.2f} m/s "
          f"z={adapter.get_uav_z(env.unwrapped):6.1f} m term={terminated}")
    if terminated or truncated:
        env.reset()
env.close()

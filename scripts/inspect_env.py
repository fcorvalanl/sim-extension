"""
Inspecciona la API de DroneEnv (útil si el simulador cambia).
Ejecutar: python scripts/inspect_env.py
"""
import inspect

from env.environment.gymnasium_env import DroneEnv

env = DroneEnv(drone_start=(0.0, 0.0, 100.0), step_durations=1.0)
u = env.unwrapped
print("Clase:", type(u), "| módulo:", type(u).__module__)
print("Constructor:", inspect.signature(type(u).__init__))
print("Acciones:", env.action_space)
print("Observaciones:", env.observation_space)
print("Firma de step:", inspect.signature(u.step))
print("Atributos:", sorted(k for k in vars(u) if not k.startswith("__")))
env.close()

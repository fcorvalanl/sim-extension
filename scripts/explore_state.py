"""
Último dato necesario para escribir los wrappers de acción y observación.
Guardar en sim-extension/scripts/ y ejecutar: python scripts/explore_state.py
"""
import numpy as np
 
from env.environment.gymnasium_env import DroneEnv
 
 
def resumen(valor, max_len=80):
    texto = repr(valor)
    return texto if len(texto) <= max_len else texto[:max_len] + "..."
 
 
env = DroneEnv(run_metrics=True, drone_start=(0.0, 0.0, 60.0), step_durations=1.0)
env.reset(seed=0)
u = env.unwrapped
 
# 1. Límites de la escena: definen el área de vuelo y la altura mínima segura
pmin, pmax = u.rt.scene_bounds_xyz()
print(f"\nLímites de la escena: min = {np.round(pmin, 1)} | max = {np.round(pmax, 1)}")
print(f"Punto más alto de la escena: {pmax[2]:.1f} m")
 
# 2. Receptores: de dónde leer sus posiciones para la observación
print(f"\nreceptores: {type(u.receptores).__name__}, largo = {len(u.receptores)}")
r0 = u.receptores[0]
print(f"Primer receptor ({type(r0).__name__}):")
if hasattr(r0, "__dict__"):
    for k, v in vars(r0).items():
        print(f"  {k}: {resumen(v)}")
else:
    print(f"  {resumen(r0)}")
 
# 3. Atributos del entorno relacionados con posiciones y potencia
print("\nAtributos del entorno:")
for k, v in vars(u).items():
    if any(p in k.lower() for p in ("pos", "rx", "goal", "power", "dbm", "area", "bound")):
        print(f"  {k}: {resumen(v)}")
 
# 4. Pose del dron (yaw incluido)
pos, rpy = u.dron_Realista.get_pose()
print(f"\nPose del dron: pos = {np.round(pos, 2)} | rpy = {np.round(rpy, 3)}")
env.close()
 
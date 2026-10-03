
"""
Exploración de Environment-drones para cerrar el diseño de sim-extension.
Guardar en sim-extension/scripts/ y ejecutar: python scripts/explore_sim.py
 
Responde tres preguntas:
  1. ¿La consigna del modo 7 es posición absoluta o desplazamiento?
  2. ¿Qué contiene info["ue_metrics"] (de dónde sale la SINR)?
  3. ¿Cuánto tarda un paso con y sin métricas?
"""
import time
 
import numpy as np
 
from env.environment.gymnasium_env import DroneEnv
 
N_STEPS = 30          # 30 pasos x 0,1 s = 3 s de vuelo
DESPLAZAMIENTO = 5.0  # metros en x
 
 
def pose(u):
    pos, rpy = u.dron_Realista.get_pose()
    return np.asarray(pos, float), np.asarray(rpy, float)
 
 
# ----------------------------------------------------------------------
# 1. Consigna absoluta o relativa
# ----------------------------------------------------------------------
env = DroneEnv(run_metrics=True)
env.reset(seed=0)
u = env.unwrapped
pos0, rpy0 = pose(u)
print(f"\nsim_dt = {u.sim_dt} s | posición inicial = {pos0} | yaw = {rpy0[2]:.3f}")
 
# Consigna [x, y, r, z] = posición inicial + 5 m en x, repetida en cada paso.
#   Si es ABSOLUTA: el dron llega a x0 + 5 y se queda ahí.
#   Si es RELATIVA: el dron sigue avanzando y z crece (se suma a la actual).
sp = np.array([pos0[0] + DESPLAZAMIENTO, pos0[1], rpy0[2], pos0[2]], dtype=np.float32)
print(f"Consigna enviada en cada paso: {sp}")
 
tiempos, info = [], {}
for t in range(N_STEPS):
    t0 = time.perf_counter()
    obs, r, terminated, truncated, info = env.step(sp)
    tiempos.append(time.perf_counter() - t0)
    if t % 5 == 4 or terminated:
        pos, _ = pose(u)
        print(f"  paso {t + 1:2d}: pos = {np.round(pos, 2)} | "
              f"vel = {np.round(u.dron_Realista.get_velocity(), 2)} | term = {terminated}")
    if terminated or truncated:
        break
 
pos_final, _ = pose(u)
print(f"\nDesplazamiento total: {np.round(pos_final - pos0, 2)}")
print("-> ABSOLUTA si x avanzó ~5 m y z no cambió; RELATIVA si avanzó mucho más o z subió.")
 
# ----------------------------------------------------------------------
# 2. Estructura de las métricas por receptor
# ----------------------------------------------------------------------
ue = info.get("ue_metrics")
print(f"\nue_metrics: tipo = {type(ue).__name__}, largo = {len(ue) if ue is not None else None}")
if ue:
    primero = ue[0]
    print(f"Primer elemento ({type(primero).__name__}):")
    if isinstance(primero, dict):
        for k, v in primero.items():
            print(f"  {k}: {type(v).__name__} = {v}")
    else:
        print(f"  {primero}")
print(f"tbler_running_per_ue: {info.get('tbler_running_per_ue')}")
 
# ----------------------------------------------------------------------
# 3. Costo por paso
# ----------------------------------------------------------------------
print(f"\nCon métricas: {np.mean(tiempos[1:]) * 1000:.0f} ms por paso (promedio)")
env.close()
 
env_rapido = DroneEnv(run_metrics=False)
env_rapido.reset(seed=0)
u2 = env_rapido.unwrapped
p0, r0 = pose(u2)
sp2 = np.array([p0[0], p0[1], r0[2], p0[2]], dtype=np.float32)   # quedarse quieto
tiempos2 = []
for _ in range(20):
    t0 = time.perf_counter()
    env_rapido.step(sp2)
    tiempos2.append(time.perf_counter() - t0)
print(f"Sin métricas: {np.mean(tiempos2[1:]) * 1000:.0f} ms por paso (promedio)")
env_rapido.close()
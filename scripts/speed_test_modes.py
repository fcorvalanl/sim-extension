"""
Comparación de modos de vuelo para comandar velocidad a altura fija.
Guardar en sim-extension/scripts/ y ejecutar: python scripts/speed_test_modes.py
 
  Modo 4 [u, v, vr, z]:  velocidad horizontal + ALTURA ABSOLUTA
  Modo 6 [vx, vy, vr, vz]: todas velocidades (necesita control de altura propio)
 
Pruebas:
  4A. Modo 4 a 10 m/s en x, altura 100 m
  4B. Modo 4 a 15 m/s en x (rapidez máxima)
  6A. Modo 6 en hover (todo en cero)
  6B. Modo 6 con vz = +1 m/s (signo)
  6C. Modo 6 a 10 m/s con control de altura PI
"""
import numpy as np
 
from env.environment.gymnasium_env import DroneEnv
 
ALTURA, DT, PASOS = 100.0, 1.0, 15
KP, KI, VZ_MAX = 1.0, 0.3, 3.0
 
 
def probar(nombre, modo, consigna):
    env = DroneEnv(mode_set_vuelo=modo, step_durations=DT, run_metrics=False,
                   drone_start=(0.0, 0.0, ALTURA))
    env.reset(seed=0)
    d = env.unwrapped.dron_Realista
    prev = np.asarray(d.get_pose()[0], float)
    estado = {"integral": 0.0}
    print(f"\n=== {nombre} ===")
    for t in range(PASOS):
        pos, rpy = d.get_pose()
        z = float(np.asarray(pos, float)[2])
        sp = consigna(z, estado)
        _, _, terminated, _, _ = env.step(sp)
        nueva = np.asarray(d.get_pose()[0], float)
        yaw = float(np.asarray(d.get_pose()[1], float)[2])
        v = np.linalg.norm(nueva[:2] - prev[:2]) / DT
        vz = (nueva[2] - prev[2]) / DT
        dir_deg = np.degrees(np.arctan2(nueva[1] - prev[1], nueva[0] - prev[0]))
        prev = nueva
        print(f"  t={t + 1:2d}s  v = {v:5.2f} m/s  dir = {dir_deg:+6.1f}°  "
              f"z = {nueva[2]:6.1f} m  vz = {vz:+5.2f}  yaw = {yaw:+.2f}  term = {terminated}")
        if terminated:
            break
    env.close()
 
 
def control_altura(z, estado):
    """Velocidad vertical PI hacia ALTURA (supone z positivo hacia arriba)."""
    error = ALTURA - z
    estado["integral"] = np.clip(estado["integral"] + error * DT, -20, 20)
    return float(np.clip(KP * error + KI * estado["integral"], -VZ_MAX, VZ_MAX))
 
 
# Modo 4: [u, v, vr, z]
probar("4A. Modo 4, 10 m/s", 4, lambda z, e: np.array([10.0, 0, 0, ALTURA], np.float32))
probar("4B. Modo 4, 15 m/s", 4, lambda z, e: np.array([15.0, 0, 0, ALTURA], np.float32))
 
# Modo 6: [vx, vy, vr, vz]
probar("6A. Modo 6, hover", 6, lambda z, e: np.array([0, 0, 0, 0], np.float32))
probar("6B. Modo 6, vz = +1", 6, lambda z, e: np.array([0, 0, 0, 1.0], np.float32))
probar("6C. Modo 6, 10 m/s con PI", 6,
       lambda z, e: np.array([10.0, 0, 0, control_altura(z, e)], np.float32))

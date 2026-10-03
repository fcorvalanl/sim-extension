
"""
Rapidez sostenida alcanzable por el dron en cada modo de vuelo.
Guardar en sim-extension/scripts/ y ejecutar: python scripts/speed_test.py
 
Modo 7: consigna de POSICIÓN [x, y, yaw, z]. Se comanda un destino 15 m
        adelante en cada paso (lo máximo que permite el wrapper actual).
Modo 6: consigna de VELOCIDAD [vx, vy, vr, vz] (según el registro de
        droneVelocityEnv.py). Se comandan 10 m/s en x.
 
Con acción sostenida en una dirección se ve la rapidez máxima real.
Sin métricas de Sionna (run_metrics=False) para que sea rápido.
"""
import numpy as np
 
from env.environment.gymnasium_env import DroneEnv
 
ALTURA, DT, PASOS = 100.0, 1.0, 20
 
 
def probar(modo, consigna):
    env = DroneEnv(mode_set_vuelo=modo, step_durations=DT, run_metrics=False,
                   drone_start=(0.0, 0.0, ALTURA))
    env.reset(seed=0)
    d = env.unwrapped.dron_Realista
    prev = np.asarray(d.get_pose()[0], float)
    print(f"\n=== Modo {modo} ===")
    for t in range(PASOS):
        pos, rpy = d.get_pose()
        pos = np.asarray(pos, float)
        sp = consigna(pos, float(rpy[2]))
        _, _, terminated, _, _ = env.step(sp)
        nueva = np.asarray(d.get_pose()[0], float)
        v = np.linalg.norm(nueva[:2] - prev[:2]) / DT
        prev = nueva
        print(f"  t={t + 1:2d}s  v = {v:5.2f} m/s  z = {nueva[2]:6.1f} m  term = {terminated}")
        if terminated:
            break
    env.close()
 
 
# Modo 7: destino 15 m adelante de la posición actual, altura fija
probar(7, lambda pos, yaw: np.array([pos[0] + 15.0, pos[1], yaw, ALTURA], np.float32))
 
# Modo 6: velocidad de 10 m/s en x, sin rotación ni velocidad vertical
probar(6, lambda pos, yaw: np.array([10.0, 0.0, 0.0, 0.0], np.float32))

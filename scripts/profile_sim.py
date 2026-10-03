"""
Perfilado de Environment-drones, sin modificar su código.
Guardar en sim-extension/scripts/ y ejecutar indicando la altura inicial:
    python scripts/profile_sim.py 20
    python scripts/profile_sim.py 60
 
Responde dos preguntas:
  1. ¿Hay colisiones alrededor del punto de partida a esa altura?
  2. ¿Qué parte del paso consume el tiempo, una vez compilado TensorFlow?
"""
import sys
import time
from collections import defaultdict
 
import numpy as np
 
from env.environment.gymnasium_env import DroneEnv
 
ALTURA = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0

DT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1

PASOS_CALENTAMIENTO = 10   # se descartan: TensorFlow compila sus grafos
PASOS_MEDICION = 40
RADIO = 0.5                # m por paso: trayectoria circular suave
 
T = defaultdict(list)
 
 
def cronometrar(obj, metodo, etiqueta):
    """Reemplaza un método de la INSTANCIA por una versión que mide su tiempo."""
    if not hasattr(obj, metodo):
        print(f"  (no existe {etiqueta}; se omite)")
        return
    original = getattr(obj, metodo)
 
    def medido(*args, **kwargs):
        t0 = time.perf_counter()
        resultado = original(*args, **kwargs)
        T[etiqueta].append(time.perf_counter() - t0)
        return resultado
 
    setattr(obj, metodo, medido)
 
 
def pose(u):
    pos, rpy = u.dron_Realista.get_pose()
    return np.asarray(pos, float), np.asarray(rpy, float)
 
 
#env = DroneEnv(run_metrics=True, drone_start=(0.0, 0.0, ALTURA))

env = DroneEnv(run_metrics=True, drone_start=(0.0, 0.0, ALTURA), step_durations=DT)

env.reset(seed=0)
u = env.unwrapped
pos0, rpy0 = pose(u)
print(f"\nAltura inicial: {ALTURA} m | posición: {pos0}")
 
# ----------------------------------------------------------------------
# 1. Colisiones alrededor del punto de partida (1 m en cada dirección)
# ----------------------------------------------------------------------
direcciones = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0),
               "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
print("Movimientos de 1 m válidos desde el inicio:")
for nombre, d in direcciones.items():
    valido = u.rt.is_move_valid(pos0, pos0 + np.array(d, float))
    print(f"  {nombre}: {valido}")
 
# ----------------------------------------------------------------------
# 2. Tiempo por componente
# ----------------------------------------------------------------------
print("\nInstrumentando componentes:")
cronometrar(u.dron_Realista, "step_move", "vuelo del dron (PyBullet)")
cronometrar(u.rt, "is_move_valid", "colisión del dron (rayos)")
cronometrar(u.rt, "move_tx", "mover transmisor")
cronometrar(u.mobility_manager, "step", "movilidad de receptores (SFM)")
cronometrar(u.rt, "update_and_store_cfr_for_step", "trazado de rayos + canal (CFR)")
cronometrar(u.rt, "sys_step", "capa física (Sionna SYS)")
cronometrar(u.rt, "run_sys_step", "métricas completas (CFR + SYS + formato)")

cronometrar(u.rt, "get_current_channel_tensor", "extraer tensor de canal")
 
tiempos_paso, terminaciones = [], 0
for t in range(PASOS_CALENTAMIENTO + PASOS_MEDICION):
    if t == PASOS_CALENTAMIENTO:
        T.clear()
        tiempos_paso.clear()
    pos, rpy = pose(u)
    ang = 2 * np.pi * t / 20
    destino = pos + RADIO * np.array([np.cos(ang), np.sin(ang), 0.0])
    sp = np.array([destino[0], destino[1], rpy[2], ALTURA], dtype=np.float32)
 
    t0 = time.perf_counter()
    _, _, terminated, truncated, _ = env.step(sp)
    tiempos_paso.append(time.perf_counter() - t0)
 
    if terminated or truncated:
        terminaciones += 1
        print(f"  Episodio terminado en el paso {t + 1} (pos = {np.round(pose(u)[0], 2)})")
        env.reset()
 
total = np.mean(tiempos_paso) * 1000
print(f"\nPaso completo: {total:.0f} ms (promedio de {len(tiempos_paso)} pasos)")
print(f"Terminaciones durante la medición: {terminaciones}\n")
for etiqueta, valores in sorted(T.items(), key=lambda kv: -np.mean(kv[1])):
    llamadas_por_paso = len(valores) / max(len(tiempos_paso), 1)
    ms_por_paso = np.sum(valores) * 1000 / max(len(tiempos_paso), 1)
    print(f"  {etiqueta:45s} {ms_por_paso:7.0f} ms/paso "
          f"({100 * ms_por_paso / total:4.1f} %, {llamadas_por_paso:.1f} llamadas/paso)")
env.close()
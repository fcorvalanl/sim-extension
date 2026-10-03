"""
Evolución de la memoria de la GPU en una corrida larga con un solo simulador.
Guardar en sim-extension/scripts/ y ejecutar las dos variantes:
 
    python scripts/memory_trend.py            # sin vaciar cachés
    python scripts/memory_trend.py 25         # vacía las cachés de Dr.Jit cada 25 pasos
 
Responde dos preguntas:
  1. ¿La memoria crece sin límite (fuga) o se estabiliza?
  2. ¿Vaciar las cachés de Dr.Jit detiene el crecimiento, y cuánto cuesta en tiempo?
"""
import subprocess
import sys
import time
 
import numpy as np
 
PASOS = 300
FLUSH_CADA = int(sys.argv[1]) if len(sys.argv) > 1 else 0
 
 
def memoria_mib():
    salida = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip()
    return int(salida.splitlines()[0])
 
 
from env.environment.gymnasium_env import DroneEnv  # noqa: E402
import drjit as dr                                   # noqa: E402
 
env = DroneEnv(mode_set_vuelo=6, step_durations=1.0, run_metrics=True,
               drone_start=(0.0, 0.0, 100.0))
env.reset(seed=0)
rng = np.random.default_rng(0)
 
print(f"Vaciado de cachés de Dr.Jit: {'cada ' + str(FLUSH_CADA) + ' pasos' if FLUSH_CADA else 'no'}")
m0 = memoria_mib()
print(f"Memoria tras crear el simulador: {m0} MiB")
 
tiempos = []
for t in range(1, PASOS + 1):
    vx, vy = rng.uniform(-3.0, 3.0, size=2)
    t0 = time.perf_counter()
    _, _, terminated, truncated, _ = env.step(np.array([vx, vy, 0.0, 0.0], np.float32))
    tiempos.append(time.perf_counter() - t0)
    if FLUSH_CADA and t % FLUSH_CADA == 0:
        dr.flush_kernel_cache()
        dr.flush_malloc_cache()
    if terminated or truncated:
        env.reset()
    if t % 25 == 0:
        m = memoria_mib()
        print(f"  paso {t:3d}: {m} MiB (+{m - m0} MiB) | "
              f"{np.mean(tiempos[-25:]) * 1000:.0f} ms/paso en los últimos 25")
 
crecimiento = (memoria_mib() - m0) / PASOS
print(f"\nCrecimiento medio: {crecimiento:.2f} MiB por paso")
print(f"Proyección a 50 000 pasos: {crecimiento * 50_000 / 1024:.1f} GiB")
env.close()

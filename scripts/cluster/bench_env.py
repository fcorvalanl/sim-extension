"""
Mide el costo por paso del entorno completo (simulador + extensión) en un escenario.
Uso (en un nodo con GPU), desde la raíz de sim-extension:
    python scripts/cluster/bench_env.py --scenario simple_street_canyon --steps 40
Imprime una línea "Paso completo: <ms> ms" para que la lea quick_check.sh.
"""
import argparse
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", default="simple_street_canyon")
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--warmup", type=int, default=5)
args = ap.parse_args()

from sim_extension.envs import make_env       # noqa: E402  (carga el simulador antes que TensorFlow)

env = make_env(args.scenario, reward="vector", action_mode="continuous")
rng = np.random.default_rng(0)
env.reset(seed=0)
times, done = [], False
for k in range(args.warmup + args.steps):
    t0 = time.perf_counter()
    _, r, term, trunc, info = env.step(rng.uniform(-1, 1, size=2).astype(np.float32))
    if k >= args.warmup:
        times.append(time.perf_counter() - t0)
    if term or trunc:
        env.reset()
print(f"Escenario {args.scenario}: SE = {info['SE']:.2f} bps/Hz | E = {info['E_total']:.1f} J | "
      f"recompensa = {np.round(r, 3)}")
print(f"Paso completo: {1000 * np.mean(times):.0f} ms (promedio de {len(times)} pasos)")
env.close()

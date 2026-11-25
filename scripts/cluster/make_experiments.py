"""
Genera la lista de experimentos: una línea por entrenamiento,
con el formato  algoritmo escenario semilla.
Ejecutar desde la raíz de sim-extension:
    python scripts/cluster/make_experiments.py > scripts/cluster/experiments.txt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

from hyperparams import SEEDS                     # noqa: E402
from sim_extension.scenarios import SCENARIOS     # noqa: E402

ALGOS = ("dqn", "ppo", "envelope", "pgmorl")
ready = [name for name, sc in SCENARIOS.items() if sc.scene_name is not None]

# Orden: semilla, escenario, algoritmo. Así cada tanda mezcla agentes y,
# si el clúster se detiene a mitad, quedan semillas completas de todos.
for seed in range(SEEDS):
    for scenario in ready:
        for algo in ALGOS:
            print(algo, scenario, seed)

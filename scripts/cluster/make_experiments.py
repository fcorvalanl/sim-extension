"""
Genera la lista de experimentos: una línea por entrenamiento,
con el formato  algoritmo escenario semilla.
Ejecutar desde la raíz de sim-extension:
    python scripts/cluster/make_experiments.py > scripts/cluster/experiments.txt
Incluye los escenarios de EXPERIMENT_SCENARIOS (hyperparams.py) que estén listos.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

from hyperparams import EXPERIMENT_SCENARIOS, SEEDS          # noqa: E402
from sim_extension.scenarios import SCENARIOS, is_ready       # noqa: E402

ALGOS = ("dqn", "ppo", "envelope", "pgmorl")
ready = [n for n in EXPERIMENT_SCENARIOS if is_ready(SCENARIOS[n])]
for n in set(EXPERIMENT_SCENARIOS) - set(ready):
    print(f"Aviso: el escenario '{n}' no está listo y se omite", file=sys.stderr)

# Orden: semilla, escenario, algoritmo. Si el clúster se detiene a mitad,
# quedan semillas completas de todos los agentes y escenarios.
for seed in range(SEEDS):
    for scenario in ready:
        for algo in ALGOS:
            print(algo, scenario, seed)

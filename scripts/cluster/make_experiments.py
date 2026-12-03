"""
Genera la lista de experimentos: una línea por entrenamiento,
con el formato  algoritmo escenario semilla.
Ejecutar desde la raíz de sim-extension:
    python scripts/cluster/make_experiments.py > scripts/cluster/experiments.txt
Incluye solo los escenarios de EXPERIMENT_SCENARIOS (training/hyperparams.py)
que estén listos (escena disponible).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

from hyperparams import EXPERIMENT_SCENARIOS, SEEDS          # noqa: E402
from sim_extension.scenarios import SCENARIOS                # noqa: E402

try:
    from sim_extension.scenarios import is_ready             # noqa: E402
except ImportError:                                           # versión sin is_ready
    def is_ready(sc):
        return sc.scene_name is not None

ALGOS = ("dqn", "ppo", "envelope", "pgmorl")
unknown = [n for n in EXPERIMENT_SCENARIOS if n not in SCENARIOS]
if unknown:
    sys.exit(f"Escenarios desconocidos en EXPERIMENT_SCENARIOS: {unknown}")
ready = [n for n in EXPERIMENT_SCENARIOS if is_ready(SCENARIOS[n])]
for n in EXPERIMENT_SCENARIOS:
    if n not in ready:
        print(f"Aviso: el escenario '{n}' no está listo y se omite", file=sys.stderr)
if not ready:
    sys.exit("Ningún escenario de EXPERIMENT_SCENARIOS está listo")

# Orden: semilla, escenario, algoritmo. Si el clúster se detiene a mitad,
# quedan semillas completas de todos los agentes y escenarios.
for seed in range(SEEDS):
    for scenario in ready:
        for algo in ALGOS:
            print(algo, scenario, seed)

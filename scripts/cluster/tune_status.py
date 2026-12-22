"""
Estado de los estudios de Optuna, sin cargar el simulador ni TensorFlow
(apto para el nodo de acceso del clúster).
Uso, desde la raíz de sim-extension:
    python scripts/cluster/tune_status.py              # todos los agentes, escenario simple_street_canyon
    python scripts/cluster/tune_status.py --scenario urban --algo dqn
"""
import argparse
import sys
from pathlib import Path

import optuna

# Presupuesto: los primeros TUNE_TRIALS intentos no interrumpidos (misma regla que tune.py).
# WAITING = reintento en cola, aún no tomado por un trabajador. "reintentos: #18<-#14"
# significa que el intento 18 repite los hiperparámetros y la semilla del 14.
# TUNE_TRIALS se importa de hyperparams.py, que solo tiene constantes: importarlo no
# carga el simulador ni TensorFlow.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
from hyperparams import TUNE_TRIALS  # noqa: E402

EDGE_FRACTION = 0.15


def edge_flags(trial):
    """Misma regla de borde que tune.py: continuo, en el 15 % exterior del rango en su
    escala; conjunto numérico de 3 o más valores, su mínimo o su máximo."""
    import math
    out = {}
    for name, d in trial.distributions.items():
        v = trial.params[name]
        if hasattr(d, "choices"):
            vals = sorted(c for c in d.choices if isinstance(c, (int, float)))
            if len(vals) == len(d.choices) and len(vals) >= 3:
                out[name] = "inferior" if v == vals[0] else "superior" if v == vals[-1] else None
        else:
            f = math.log10 if getattr(d, "log", False) else (lambda x: x)
            pos = (f(v) - f(d.low)) / (f(d.high) - f(d.low))
            out[name] = ("inferior" if pos < EDGE_FRACTION else
                         "superior" if pos > 1 - EDGE_FRACTION else None)
    return {k: v for k, v in out.items() if v}


ap = argparse.ArgumentParser()
ap.add_argument("--scenario", default="simple_street_canyon")
ap.add_argument("--algo", nargs="*", default=["dqn", "ppo", "envelope", "pgmorl"])
ap.add_argument("--dir", default="tuning", help="tuning (búsqueda vigente) o tuning/ronda1")
ap.add_argument("--trials", type=int, default=None,
                help="presupuesto de intentos (por defecto, TUNE_TRIALS; 2 con --dir tuning_smoke)")
args = ap.parse_args()
optuna.logging.set_verbosity(optuna.logging.WARNING)
# Igual que tune.py: 2 intentos en las pruebas de humo, TUNE_TRIALS en la búsqueda real
N = args.trials or (2 if Path(args.dir).name == "tuning_smoke" else TUNE_TRIALS)

for algo in args.algo:
    path = Path(args.dir) / args.scenario / f"{algo}.journal"
    if not path.exists():
        print(f"{algo:9s} sin estudio ({path})")
        continue
    from optuna.storages.journal import JournalFileBackend
    storage = optuna.storages.JournalStorage(JournalFileBackend(str(path)))
    study = optuna.load_study(study_name=f"{algo}_{args.scenario}", storage=storage)
    S = optuna.trial.TrialState
    interr = [t.number for t in study.trials if t.user_attrs.get("interrumpido")]
    validos = sorted((t for t in study.trials if not t.user_attrs.get("interrumpido")),
                     key=lambda t: t.number)
    dentro, fuera = validos[:N], [t.number for t in validos[N:]]
    cuenta = {s.name: sum(t.state == s for t in dentro) for s in S}
    cuenta = {k: v for k, v in cuenta.items() if v}
    completos = [t for t in dentro if t.state == S.COMPLETE]
    if completos:
        b = max(completos, key=lambda t: t.value)
        mejor = f"mejor #{b.number} = {b.value:.4f} {b.params}"
        borde = edge_flags(b)
        if borde:
            mejor += " | BORDE: " + ", ".join(f"{k} {v}" for k, v in borde.items())
    else:
        mejor = "sin intentos completos"
    extra = f" | fuera del presupuesto: {fuera}" if fuera else ""
    extra += f" | interrumpidos: {interr}" if interr else ""
    reint = [f"#{t.number}<-#{t.user_attrs['reintento_de']}" for t in dentro
             if "reintento_de" in t.user_attrs]
    extra += f" | reintentos: {', '.join(reint)}" if reint else ""
    falta = N - len(dentro)
    extra += f" | faltan {falta}" if falta > 0 else ""
    listo = Path(args.dir) / f"{algo}_best.json"
    print(f"{algo:9s} {cuenta} | {mejor}{extra} | best.json: {'sí' if listo.exists() else 'no'}")

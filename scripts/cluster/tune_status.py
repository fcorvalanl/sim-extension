"""
Estado de los estudios de Optuna, sin cargar el simulador ni TensorFlow
(apto para el nodo de acceso del clúster).
Uso, desde la raíz de sim-extension:
    python scripts/cluster/tune_status.py              # todos los agentes, escenario simple_street_canyon
    python scripts/cluster/tune_status.py --scenario urban --algo dqn
"""
import argparse
from pathlib import Path

import optuna

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", default="simple_street_canyon")
ap.add_argument("--algo", nargs="*", default=["dqn", "ppo", "envelope", "pgmorl"])
ap.add_argument("--dir", default="tuning")
args = ap.parse_args()
optuna.logging.set_verbosity(optuna.logging.WARNING)

for algo in args.algo:
    path = Path(args.dir) / args.scenario / f"{algo}.journal"
    if not path.exists():
        print(f"{algo:9s} sin estudio ({path})")
        continue
    from optuna.storages.journal import JournalFileBackend
    storage = optuna.storages.JournalStorage(JournalFileBackend(str(path)))
    study = optuna.load_study(study_name=f"{algo}_{args.scenario}", storage=storage)
    S = optuna.trial.TrialState
    cuenta = {s.name: sum(t.state == s for t in study.trials) for s in S}
    cuenta = {k: v for k, v in cuenta.items() if v}
    completos = [t for t in study.trials if t.state == S.COMPLETE]
    mejor = (f"mejor #{study.best_trial.number} = {study.best_value:.4f} {study.best_params}"
             if completos else "sin intentos completos")
    listo = Path(args.dir) / f"{algo}_best.json"
    print(f"{algo:9s} {cuenta} | {mejor} | best.json: {'sí' if listo.exists() else 'no'}")

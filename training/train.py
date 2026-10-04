"""
Lógica de entrenamiento.
Ejemplos:
  python training/train.py --algo envelope --scenario urban --seed 0
  python training/train.py --algo pgmorl --scenario urban --steps 500 --smoke
Guarda en results/<escenario>/<algo>/seed<k>/ (o results_smoke/ con --smoke)
el modelo, los registros y config.json.
 
Si existe tuning/<algo>_best.json (resultado de tune.py), usa esos
hiperparámetros; --no-tuned lo desactiva. Las pruebas rápidas solo los usan si
se indica la carpeta con --tuned-dir (por ejemplo, tuning_smoke).
"""
import argparse
import json
from pathlib import Path
 
import numpy as np
 
# agents debe importarse primero: carga el simulador antes que TensorFlow
from agents import MONO, MULTI, build_mono, build_multi, eval_env
from pgmorl_utils import save_pgmorl, wrap_eval_env
from hyperparams import (ACTION_MODE, DEVICE, HYPERPARAMS, REF_POINT, SMOKE_MAX_STEPS,
                         SMOKE_OVERRIDES, SMOKE_TRAIN_KWARGS, TOTAL_STEPS, TRAIN_KWARGS)
from sim_extension.energy import UAVParams
from sim_extension.envs import SE_CRITERION, SINR_MIN_DB
from sim_extension.scenarios import SCENARIOS, get_scenario
 
 
def load_tuned(algo, directory):
    path = Path(directory) / f"{algo}_best.json"
    return (json.loads(path.read_text()), str(path)) if path.exists() else (None, None)
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=MONO + MULTI, required=True)
    ap.add_argument("--scenario", choices=list(SCENARIOS), required=True)
    ap.add_argument("--steps", type=int, default=TOTAL_STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true",
                    help="prueba rápida: episodios cortos y umbrales de aprendizaje reducidos")
    ap.add_argument("--no-tuned", action="store_true",
                    help="ignora los hiperparámetros ajustados y usa los valores por defecto")
    ap.add_argument("--tuned-dir", default=None,
                    help="carpeta de <algo>_best.json (por defecto: tuning; en pruebas "
                         "rápidas no se usa ninguna salvo que se indique)")
    args = ap.parse_args()
 
    root = Path("results_smoke" if args.smoke else "results")
    out = root / args.scenario / args.algo / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
 
    hp = dict(HYPERPARAMS[args.algo])
    tuned, tuned_path = None, None
    if not args.no_tuned and (args.tuned_dir or not args.smoke):
        tuned, tuned_path = load_tuned(args.algo, args.tuned_dir or "tuning")
    if tuned:
        hp.update(tuned["params"])
        print(f"Hiperparámetros ajustados desde {tuned_path}: {tuned['params']}")
    if args.algo == "envelope":
        # Calendarios de exploración y homotopía sobre todo el presupuesto,
        # igual que en la búsqueda de hiperparámetros (tune.py)
        hp.setdefault("epsilon_decay_steps", args.steps)
        hp.setdefault("homotopy_decay_steps", args.steps)
    train_kw = dict(TRAIN_KWARGS.get(args.algo, {}))
    if args.smoke:
        hp.update(SMOKE_OVERRIDES[args.algo])
        train_kw.update(SMOKE_TRAIN_KWARGS.get(args.algo, {}))
 
    # Registro de todo lo necesario para replicar el experimento
    scenario_params = get_scenario(args.scenario).to_dict()
    if args.smoke:
        scenario_params["max_steps"] = SMOKE_MAX_STEPS
    config = dict(vars(args), action_mode=ACTION_MODE[args.algo], device=DEVICE[args.algo],
                  tuned_from=(None if not tuned else
                              dict(file=tuned_path,
                                   best_trial=tuned["best_trial"],
                                   best_value=tuned["best_value"])),
                  hyperparams=hp, train_kwargs=train_kw, ref_point=REF_POINT,
                  se_criterion=SE_CRITERION, sinr_min_db=SINR_MIN_DB,
                  scenario_params=scenario_params, uav_params=UAVParams().__dict__)
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))
 
    if args.algo in MONO:
        model = build_mono(args.algo, args.scenario, hp, args.seed, out, smoke=args.smoke)
        model.learn(args.steps)
        model.save(out / "model")
    else:
        agent = build_multi(args.algo, args.scenario, hp, args.seed, REF_POINT,
                            smoke=args.smoke)
        ev = eval_env(args.algo, args.scenario, smoke=args.smoke)
        if args.algo == "pgmorl":
            # PGMORL entrena con observaciones normalizadas: su evaluación debe usar
            # la misma normalización (ver pgmorl_utils.py)
            ev = wrap_eval_env(ev, agent)
        agent.train(total_timesteps=args.steps, eval_env=ev,
                    ref_point=np.array(REF_POINT), **train_kw)
        if args.algo == "pgmorl":
            save_pgmorl(agent, out)
        else:
            agent.save(save_dir=str(out))
 
 
if __name__ == "__main__":
    main()

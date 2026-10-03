"""
Lógica de entrenamiento.
Ejemplos:
  python training/train.py --algo envelope --scenario urban --seed 0
  python training/train.py --algo pgmorl --scenario urban --steps 500 --smoke
Guarda en results/<escenario>/<algo>/seed<k>/ (o results_smoke/ con --smoke)
el modelo, los registros y config.json.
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
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=MONO + MULTI, required=True)
    ap.add_argument("--scenario", choices=list(SCENARIOS), required=True)
    ap.add_argument("--steps", type=int, default=TOTAL_STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true",
                    help="prueba rápida: episodios cortos y umbrales de aprendizaje reducidos")
    args = ap.parse_args()
 
    root = Path("results_smoke" if args.smoke else "results")
    out = root / args.scenario / args.algo / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
 
    hp = dict(HYPERPARAMS[args.algo])
    train_kw = dict(TRAIN_KWARGS.get(args.algo, {}))
    if args.smoke:
        hp.update(SMOKE_OVERRIDES[args.algo])
        train_kw.update(SMOKE_TRAIN_KWARGS.get(args.algo, {}))
 
    # Registro de todo lo necesario para replicar el experimento
    scenario_params = get_scenario(args.scenario).to_dict()
    if args.smoke:
        scenario_params["max_steps"] = SMOKE_MAX_STEPS
    config = dict(vars(args), action_mode=ACTION_MODE[args.algo], device=DEVICE[args.algo],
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

"""Curvas de aprendizaje: entrena un agente con su mejor configuración y lo valida
cada cierto número de pasos, con el MISMO procedimiento de validación de la
búsqueda (tune.py): razón SE/energía en 2 episodios para DQN y PPO, e hipervolumen
físico para Envelope y PGMORL.

Uso, desde la raíz de sim-extension:
    python training/curves.py --algo ppo --seed 0
    python training/curves.py --algo dqn --seed 1 --steps 150000 --every 5000

Hiperparámetros, en este orden: --defaults (los valores por defecto de hyperparams.py,
para la prueba de convergencia ANTES de la búsqueda); --params <archivo>; si no,
tuning/<agente>_best.json;
si no existe (búsqueda aún en curso, como Envelope en la ronda 2), el mejor intento
COMPLETO del estudio en este momento (se lee el journal sin escribir en él).
Resultado: curves/<escenario>/<agente>_seed<semilla>.json. Se reescribe en cada
validación, así que si el trabajo se corta queda guardado lo medido hasta ahí.

Calendarios: la exploración de DQN y los decaimientos de Envelope se fijan sobre el
total de pasos (--steps), igual que en un entrenamiento de ese largo. La curva
muestra, por lo tanto, un entrenamiento de --steps pasos, no uno de 50.000 alargado.

PGMORL no se entrena por tramos: se valida su archivo de políticas cada vez que
PGMORL evalúa a su población (al terminar el calentamiento y cada generación), con
la estructura del entrenamiento final (HYPERPARAMS), no la reducida de la búsqueda.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import tune  # carga el simulador antes que TensorFlow, igual que tune.py
from tune import (ACTION_MODE, HYPERPARAMS, REF_POINT, SEARCH_ROUND, VAL_SEED_BASE,
                  FrozenObsNormalization, UAVParams, build_multi, eval_env, find_obs_normalizer,
                  get_scenario, hypervolume_physical, make_env, pgmorl_actor, validate_points,
                  worst_energy_J, wrap_eval_env)


def default_params(algo):
    """Valores por defecto (HYPERPARAMS) de los hiperparámetros que busca tune.suggest.

    Se recorre suggest() con un intento que anota cada nombre y responde con el valor
    de HYPERPARAMS; si un hiperparámetro buscado no tiene valor por defecto, se usa el
    centro de su rango (geométrico si es logarítmico) o la opción central."""
    base = HYPERPARAMS[algo]

    class DefaultTrial:
        params, filled = {}, []

        def suggest_float(self, name, low, high, log=False, **_):
            if name not in base:
                self.filled.append(name)
            v = base.get(name, float(np.sqrt(low * high)) if log else (low + high) / 2)
            self.params[name] = v
            return v

        def suggest_categorical(self, name, choices):
            if name not in base:
                self.filled.append(name)
            v = base.get(name, choices[len(choices) // 2])
            self.params[name] = v
            return v

        def suggest_int(self, name, low, high, **_):
            if name not in base:
                self.filled.append(name)
            v = base.get(name, (low + high) // 2)
            self.params[name] = v
            return v

    t = DefaultTrial()
    tune.suggest(t, algo)
    if t.filled:
        print(f"AVISO: sin valor por defecto en hyperparams.py para {t.filled}; "
              "se usa el centro de su rango de búsqueda.")
    return dict(t.params), dict(source="hyperparams.py (valores por defecto)", filled=t.filled)


def load_params(algo, scenario, path=None):
    """Hiperparámetros y su origen (ver la ayuda del módulo)."""
    src = Path(path or f"tuning/{algo}_best.json")
    if path or src.exists():
        best = json.loads(src.read_text())
        return best["params"], dict(source=str(src), trial=best.get("best_trial"),
                                    value=best.get("best_value"), round=best.get("round"))
    import optuna
    journal = Path("tuning") / scenario / f"{algo}.journal"
    try:                                           # Optuna 4.x
        from optuna.storages.journal import JournalFileBackend
        backend = JournalFileBackend(str(journal))
    except ImportError:                            # Optuna 3.x
        backend = optuna.storages.JournalFileStorage(str(journal))
    study = optuna.load_study(study_name=f"{algo}_{scenario}",
                              storage=optuna.storages.JournalStorage(backend))
    best = study.best_trial                        # solo intentos COMPLETE
    done = sum(t.state.name == "COMPLETE" for t in study.trials)
    print(f"AVISO: no existe {src}; se usa el mejor intento hasta ahora del estudio "
          f"({done} completos): #{best.number} = {best.value:.4f}")
    return best.params, dict(source=str(journal), trial=best.number, value=best.value,
                             round=SEARCH_ROUND[algo], provisional=True, complete_trials=done)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--algo", required=True, choices=["dqn", "ppo", "envelope", "pgmorl"])
    ap.add_argument("--scenario", default="simple_street_canyon")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--every", type=int, default=5_000)
    ap.add_argument("--params", help="best.json con los hiperparámetros "
                                     "(por defecto tuning/<agente>_best.json)")
    ap.add_argument("--defaults", action="store_true",
                    help="valores por defecto de hyperparams.py (prueba antes de la búsqueda)")
    ap.add_argument("--tag", help="sufijo del archivo de salida (con --defaults: 'defecto')")
    ap.add_argument("--out", default="curves")
    args = ap.parse_args()

    if args.defaults:
        params, origin = default_params(args.algo)
    else:
        params, origin = load_params(args.algo, args.scenario, args.params)
    tag = args.tag or ("defecto" if args.defaults else "")
    suffix = f"_{tag}" if tag else ""
    out = Path(args.out) / args.scenario / f"{args.algo}_seed{args.seed}{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    res = dict(algo=args.algo, scenario=args.scenario, seed=args.seed, steps=args.steps, tag=tag,
               every=args.every, params=params, params_origin=origin,
               started=datetime.now().isoformat(timespec="seconds"),
               metric="razon_se_energia" if args.algo in ("dqn", "ppo") else "hipervolumen_fisico",
               curve=[], finished=False)
    try:
        res["git"] = tune._git_state()
    except Exception:          # el registro del commit es informativo
        pass

    def record(step, value, **extra):
        res["curve"].append(dict(steps=int(step), value=float(value),
                                 elapsed_s=round(time.time() - t0, 1), **extra))
        out.write_text(json.dumps(res, indent=2))
        print(f"[{datetime.now():%H:%M:%S}] {args.algo} semilla {args.seed}: "
              f"{int(step):>7} pasos -> {float(value):.4f}", flush=True)

    try:                                   # escenario completo (incluye la movilidad)
        res["scenario_params"] = get_scenario(args.scenario).to_dict()
    except Exception:
        pass
    runs = Path(args.out) / "runs" / (tag or "mejor")
    if args.algo == "pgmorl":
        _pgmorl(args, params, record)
    else:
        _segmented(args, params, record, runs)

    res["finished"] = True
    res["elapsed_s"] = round(time.time() - t0, 1)
    out.write_text(json.dumps(res, indent=2))
    print(f"Guardado en {out}")


def _segmented(args, params, record, runs):
    """DQN, PPO y Envelope: el mismo objetivo de tune.py, con una validación cada
    --every pasos y sin poda. Los hiperparámetros quedan fijos (FixedTrial)."""
    import optuna

    class CurveTrial(optuna.trial.FixedTrial):
        def report(self, value, step):            # step = índice de la validación
            record((step + 1) * args.every, value)

        def should_prune(self):
            return False

    tune.TUNING_DIR = runs                         # modelos y registros (monitor) de cada curva
    tune.TUNE_REPORTS = max(args.steps // args.every, 1)
    objective = tune.make_objective(args.algo, args.scenario, args.steps, smoke=False)
    objective(CurveTrial(params, number=args.seed))


def _pgmorl(args, params, record):
    sc = get_scenario(args.scenario)
    E_ref = UAVParams().P_hover * sc.dt                       # igual que tune.make_objective
    hv_ref = np.array([0.0, -worst_energy_J(sc, sc.max_steps)])
    val_env = make_env(args.scenario, reward="vector", action_mode=ACTION_MODE["pgmorl"],
                       max_steps=sc.max_steps)
    hp = dict(HYPERPARAMS["pgmorl"])                          # estructura del entrenamiento final
    hp.update(params)
    agent = build_multi("pgmorl", args.scenario, hp, args.seed, REF_POINT, smoke=False, log=False)
    ev = wrap_eval_env(eval_env("pgmorl", args.scenario, smoke=False), agent)

    original = agent._PGMORL__eval_all_agents                 # método privado de MORL-Baselines

    def eval_and_validate(*a, **k):
        original(*a, **k)
        norm = find_obs_normalizer(agent.env)
        env = FrozenObsNormalization(val_env, norm.obs_rms, getattr(norm, "epsilon", 1e-8))
        policies = [pgmorl_actor(ind.networks) for ind in agent.archive.individuals]
        hv = hypervolume_physical(validate_points(policies, env, [VAL_SEED_BASE], E_ref), hv_ref)
        record(agent.global_step, hv, politicas=len(policies))

    agent._PGMORL__eval_all_agents = eval_and_validate
    try:
        agent.train(total_timesteps=args.steps, eval_env=ev, ref_point=np.array(REF_POINT))
    finally:
        val_env.close()


if __name__ == "__main__":
    main()

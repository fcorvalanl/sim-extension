"""
Búsqueda de hiperparámetros con Optuna (parte de la metodología).

Cada ejecución de este script es un "trabajador": toma intentos (trials) de un
estudio compartido y los ejecuta hasta que el estudio completa TUNE_TRIALS.
Varios trabajadores pueden correr en paralelo (en el clúster, varios por GPU),
porque el estudio se guarda en un archivo de registro (JournalStorage) apto
para sistemas de archivos de red.

Reglas de la búsqueda (iguales para los cuatro agentes):
  - El mismo número de intentos y el mismo presupuesto de pasos por intento.
  - Episodios de VALIDACIÓN con semillas propias (20 000+), distintas de las
    de entrenamiento y de las de la evaluación final (10 000+).
  - El factor de descuento, los espacios de observación y acción y las
    recompensas NO se buscan: son parte del diseño del problema.
Métrica a maximizar:
  - DQN, PPO: razón media del episodio (su objetivo).
  - Envelope, PGMORL: hipervolumen del frente de validación, en unidades
    físicas, con un punto de referencia fijo: SE = 0 y la energía de un
    episodio completo en vuelo estacionario, aumentada en 5 %.

Ejemplos (desde la raíz de sim-extension):
  python training/tune.py --algo dqn --scenario urban
  python training/tune.py --algo envelope --scenario urban --smoke
  python training/tune.py --algo dqn --scenario urban --report   # solo informa
"""
import argparse
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

# agents debe importarse primero: carga el simulador antes que TensorFlow
from agents import build_mono, build_multi, eval_env
from evaluate import pgmorl_actor, preference_grid, run_episode
from hyperparams import (ACTION_MODE, HYPERPARAMS, REF_POINT, SMOKE_MAX_STEPS,
                         SMOKE_OVERRIDES, TUNE_PGMORL_STRUCTURE,
                         TUNE_REPORTS, TUNE_STEPS, TUNE_TRIALS, VAL_EPISODES_MONO,
                         VAL_SEED_BASE, VAL_WEIGHTS_ENVELOPE)
from pgmorl_utils import FrozenObsNormalization, find_obs_normalizer, wrap_eval_env
from sim_extension.energy import UAVParams, dbm_to_w, hover_step_energy
from sim_extension.envs import make_env
from sim_extension.scenarios import SCENARIOS, get_scenario

TUNING_DIR = Path("tuning")


# ---------------------------------------------------------------------------
# Espacios de búsqueda: dos o tres hiperparámetros influyentes por agente
#
# Ronda 1 (02 a 08-12-2026): tasa de aprendizaje de 1e-5 a 1e-3 en los cuatro agentes.
# Ronda 2 (desde el 21-12-2026): la regla de borde del protocolo se aplica a todo
# hiperparámetro buscado (ver edge_flags). Un rango cuyo mejor valor quedó en un borde
# se desplaza hacia ese borde, conservando su ancho:
#   - continuo: medio ancho en su escala (tasa de PPO y PGMORL: 1e-4 a 1e-2);
#   - conjunto ordenado: un valor (sale el del extremo opuesto y entra el siguiente
#     de la progresión).
# Los miembros de una pareja (DQN-Envelope, PPO-PGMORL) que compartían un rango lo
# siguen compartiendo (regla C del protocolo). La ronda 1 queda en tuning/ronda1/.
# ---------------------------------------------------------------------------
SEARCH_ROUND = {"dqn": 1, "ppo": 2, "envelope": 2, "pgmorl": 2}
LR_RANGE = {"dqn": (1e-5, 1e-3), "envelope": (1e-5, 1e-3),
            "ppo": (1e-4, 1e-2), "pgmorl": (1e-4, 1e-2)}     # ronda 1: todos (1e-5, 1e-3)
ENT_COEF_CHOICES = [0.001, 0.01, 0.1]          # PPO y PGMORL; ronda 1: [0.0, 0.001, 0.01]
ENVELOPE_TARGET_CHOICES = [50, 100, 200, 500]  # ronda 1: [100, 200, 500, 1000]
EDGE_FRACTION = 0.15   # borde de un rango continuo: el 15 % exterior, en su escala


def edge_flags(trial):
    """Hiperparámetros del intento que quedaron en un borde de su rango (regla del protocolo).

    Continuo: su posición en el rango, en la escala de la búsqueda (logarítmica o lineal),
    cae en el 15 % exterior. Equivale a los umbrales de la ronda 1 para la tasa de
    aprendizaje (bajo 2e-5 o sobre 5e-4 en 1e-5 a 1e-3). Conjunto numérico de 3 o más
    valores: es su mínimo o su máximo. Devuelve {nombre: "inferior" | "superior"}."""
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


def suggest(trial, algo):
    lr = trial.suggest_float("learning_rate", *LR_RANGE[algo], log=True)
    if algo == "dqn":
        return dict(learning_rate=lr,
                    exploration_fraction=trial.suggest_float("exploration_fraction", 0.1, 0.5),
                    target_update_interval=trial.suggest_categorical(
                        "target_update_interval", [500, 1000, 2000]))
    if algo == "ppo":
        return dict(learning_rate=lr,
                    n_steps=trial.suggest_categorical("n_steps", [256, 512, 1024]),
                    ent_coef=trial.suggest_categorical("ent_coef", ENT_COEF_CHOICES))
    if algo == "envelope":
        return dict(learning_rate=lr,
                    target_net_update_freq=trial.suggest_categorical(
                        "target_net_update_freq", ENVELOPE_TARGET_CHOICES))
    if algo == "pgmorl":
        return dict(learning_rate=lr,
                    ent_coef=trial.suggest_categorical("ent_coef", ENT_COEF_CHOICES))
    raise ValueError(algo)


# ---------------------------------------------------------------------------
# Métricas de validación
# ---------------------------------------------------------------------------
def worst_energy_J(sc, max_steps):
    """Energía de un episodio completo en vuelo estacionario, +5 %."""
    p = UAVParams(P_tx=dbm_to_w(sc.tx_power_dbm))
    return 1.05 * hover_step_energy(p, sc.dt) * max_steps


def hypervolume_physical(points, ref):
    """Hipervolumen 2D de puntos [SE, -energía], ambos maximizados."""
    p = np.asarray(points, dtype=float)
    keep = [i for i, a in enumerate(p) if not np.any(np.all(p >= a, 1) & np.any(p > a, 1))]
    p = p[keep]
    p = p[np.all(p > ref, axis=1)]
    if len(p) == 0:
        return 0.0
    p = p[np.argsort(-p[:, 0])]
    hv, prev = 0.0, ref[1]
    for f1, f2 in p:
        hv += (f1 - ref[0]) * (f2 - prev)
        prev = f2
    return float(hv)


def validate_mono(model, val_env, seeds, E_ref):
    act = lambda obs: model.predict(obs, deterministic=True)[0]   # noqa: E731
    return float(np.mean([run_episode(val_env, act, s, E_ref)["ratio"] for s in seeds]))


def validate_points(policies, val_env, seeds, E_ref):
    points = []
    for act in policies:
        eps = [run_episode(val_env, act, s, E_ref) for s in seeds]
        points.append([np.mean([e["se_mean"] for e in eps]),
                       -np.mean([e["energy_J"] for e in eps])])
    return points


# ---------------------------------------------------------------------------
# Objetivo de Optuna
# ---------------------------------------------------------------------------
def make_objective(algo, scenario, steps, smoke):
    import optuna

    sc = get_scenario(scenario)
    max_steps = SMOKE_MAX_STEPS if smoke else sc.max_steps
    E_ref = UAVParams().P_hover * sc.dt
    hv_ref = np.array([0.0, -worst_energy_J(sc, max_steps)])
    val_seeds = [VAL_SEED_BASE + i for i in range(VAL_EPISODES_MONO)]
    val_seed_multi = [VAL_SEED_BASE]
    report_every = max(steps // TUNE_REPORTS, 1)

    def objective(trial):
        hp = dict(HYPERPARAMS[algo])
        hp.update(suggest(trial, algo))
        if smoke:                       # pruebas rápidas: umbrales reducidos
            hp.update(SMOKE_OVERRIDES[algo])
        elif algo == "pgmorl":          # estructura reducida al presupuesto de búsqueda
            hp.update(TUNE_PGMORL_STRUCTURE)
        out = TUNING_DIR / scenario / algo / f"trial{trial.number}"
        out.mkdir(parents=True, exist_ok=True)
        val_env = make_env(scenario, reward="vector", action_mode=ACTION_MODE[algo],
                           max_steps=max_steps)
        try:
            if algo in ("dqn", "ppo"):
                return _objective_mono(trial, algo, scenario, hp, out, steps, smoke,
                                       report_every, val_env, val_seeds, E_ref, optuna)
            if algo == "envelope":
                return _objective_envelope(trial, scenario, hp, steps, smoke, report_every,
                                           val_env, val_seed_multi, E_ref, hv_ref, optuna)
            return _objective_pgmorl(trial, scenario, hp, steps, smoke, val_env,
                                     val_seed_multi, E_ref, hv_ref)
        finally:
            val_env.close()

    return objective


def _objective_mono(trial, algo, scenario, hp, out, steps, smoke, report_every,
                    val_env, seeds, E_ref, optuna):
    from stable_baselines3.common.callbacks import BaseCallback

    class TrialEval(BaseCallback):
        """Valida cada `report_every` pasos, informa a Optuna y detiene si se poda.
        Se usa un callback (y no entrenamientos por tramos) para no alterar los
        calendarios de exploración y de tasa de aprendizaje de SB3."""
        def __init__(self):
            super().__init__()
            self.k, self.pruned, self.last = 0, False, None

        def _on_step(self):
            if self.num_timesteps % report_every:
                return True
            self.last = validate_mono(self.model, val_env, seeds, E_ref)
            trial.report(self.last, self.k)
            self.k += 1
            if trial.should_prune():
                self.pruned = True
                return False
            return True

    model = build_mono(algo, scenario, hp, seed=trial_seed(trial), out=out, smoke=smoke)
    cb = TrialEval()
    model.learn(steps, callback=cb)
    if cb.pruned:
        raise optuna.TrialPruned()
    return validate_mono(model, val_env, seeds, E_ref)


def _objective_envelope(trial, scenario, hp, steps, smoke, report_every, val_env,
                        seeds, E_ref, hv_ref, optuna):
    # Calendarios explícitos sobre el presupuesto completo, para que entrenar
    # por tramos no reinicie la exploración ni la homotopía.
    hp.update(epsilon_decay_steps=steps, homotopy_decay_steps=steps)
    agent = build_multi("envelope", scenario, hp, trial_seed(trial), REF_POINT, smoke=smoke, log=False)
    weights = preference_grid(VAL_WEIGHTS_ENVELOPE)
    done, k, hv = 0, 0, 0.0
    while done < steps:
        chunk = min(report_every, steps - done)
        agent.train(total_timesteps=chunk, eval_env=None, ref_point=None,
                    reset_num_timesteps=(done == 0))
        done += chunk
        policies = [(lambda w: lambda obs: agent.eval(obs, w))(w) for w in weights]
        hv = hypervolume_physical(validate_points(policies, val_env, seeds, E_ref), hv_ref)
        trial.report(hv, k)
        k += 1
        if done < steps and trial.should_prune():
            raise optuna.TrialPruned()
    return hv


def _objective_pgmorl(trial, scenario, hp, steps, smoke, val_env, seeds, E_ref, hv_ref):
    # PGMORL no puede entrenarse por tramos (su calentamiento siempre se ejecuta
    # completo): cada intento corre su estructura de búsqueda completa, sin poda.
    agent = build_multi("pgmorl", scenario, hp, trial_seed(trial), REF_POINT, smoke=smoke, log=False)
    ev = wrap_eval_env(eval_env("pgmorl", scenario, smoke=smoke), agent)
    agent.train(total_timesteps=steps, eval_env=ev, ref_point=np.array(REF_POINT))
    norm = find_obs_normalizer(agent.env)
    env = FrozenObsNormalization(val_env, norm.obs_rms, getattr(norm, "epsilon", 1e-8))
    policies = [pgmorl_actor(ind.networks) for ind in agent.archive.individuals]
    return hypervolume_physical(validate_points(policies, env, seeds, E_ref), hv_ref)


# ---------------------------------------------------------------------------
# Constantes del muestreador y de la poda: se usan en open_study y quedan en el registro
TPE_STARTUP_TRIALS = 5
PRUNER_STARTUP_TRIALS = 4
PRUNER_WARMUP_STEPS = 1


def open_study(algo, scenario):
    import optuna
    path = TUNING_DIR / scenario / f"{algo}.journal"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:                                           # Optuna 4.x
        from optuna.storages.journal import JournalFileBackend
        backend = JournalFileBackend(str(path))
    except ImportError:                            # Optuna 3.x
        backend = optuna.storages.JournalFileStorage(str(path))
    storage = optuna.storages.JournalStorage(backend)
    sampler = optuna.samplers.TPESampler(n_startup_trials=TPE_STARTUP_TRIALS, constant_liar=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=PRUNER_STARTUP_TRIALS,
                                         n_warmup_steps=PRUNER_WARMUP_STEPS)
    return optuna.create_study(study_name=f"{algo}_{scenario}", storage=storage,
                               sampler=sampler, pruner=pruner, direction="maximize",
                               load_if_exists=True)


def _git_state():
    """Commit de sim-extension y cantidad de archivos modificados respecto de él."""
    def run(*cmd):
        try:
            return subprocess.run(["git", *cmd], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = run("rev-parse", "HEAD") or None
    dirty = run("status", "--porcelain", "--untracked-files=no")
    return dict(commit=commit, modified_files=len(dirty.splitlines()) if commit else None)


def _versions():
    from importlib.metadata import PackageNotFoundError, version
    out = dict(python=platform.python_version())
    for pkg in ("optuna", "stable-baselines3", "morl-baselines", "torch", "sionna",
                "mitsuba", "numpy", "gymnasium", "mo-gymnasium"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


def run_config(algo, scenario, steps, smoke, best_params, distributions=None):
    """Todo lo necesario para repetir la búsqueda y entrenar con su resultado.

    Mismo espíritu que el config.json de train.py: valores fijos, valores buscados,
    espacio de búsqueda, escenario, UAV, reglas de validación, código y versiones.
    """
    sc = get_scenario(scenario)
    max_steps = SMOKE_MAX_STEPS if smoke else sc.max_steps
    fixed = dict(HYPERPARAMS[algo])
    overrides = dict(SMOKE_OVERRIDES[algo]) if smoke else (
        dict(TUNE_PGMORL_STRUCTURE) if algo == "pgmorl" else {})
    tuned = {**fixed, **best_params, **overrides}    # exactamente lo que usó el intento
    scenario_params = sc.to_dict()
    scenario_params["max_steps"] = max_steps
    space = None
    if distributions:
        from optuna.distributions import distribution_to_json
        space = {k: json.loads(distribution_to_json(d)) for k, d in distributions.items()}
    return dict(
        created=datetime.now().astimezone().isoformat(timespec="seconds"),
        smoke=smoke,
        action_mode=ACTION_MODE[algo],
        fixed_hyperparams=fixed,              # valores de hyperparams.py antes de buscar
        tune_overrides=overrides,             # solo durante la búsqueda (no en el entrenamiento)
        trial_hyperparams=tuned,              # valores completos del mejor intento
        search_space=space,
        search=dict(round=SEARCH_ROUND[algo], trials=2 if smoke else TUNE_TRIALS, steps_per_trial=steps,
                    reports_per_trial=TUNE_REPORTS,
                    sampler=dict(name="TPESampler", n_startup_trials=TPE_STARTUP_TRIALS,
                                 constant_liar=True),
                    pruner=dict(name="MedianPruner", n_startup_trials=PRUNER_STARTUP_TRIALS,
                                n_warmup_steps=PRUNER_WARMUP_STEPS)),
        validation=dict(seed_base=VAL_SEED_BASE, episodes_mono=VAL_EPISODES_MONO,
                        weights_envelope=VAL_WEIGHTS_ENVELOPE,
                        hv_ref_physical=[0.0, -worst_energy_J(sc, max_steps)]),
        ref_point=REF_POINT,
        scenario_params=scenario_params,
        uav_params=vars(UAVParams(P_tx=dbm_to_w(sc.tx_power_dbm))),
        code=_git_state(),
        versions=_versions(),
    )


INTERRUPTED = "interrumpido"   # atributo de usuario que marca un intento cortado por una causa externa
RETRY_OF = "reintento_de"      # atributo de usuario: número del intento original que este repite


def origin(t):
    """Número del intento original: el propio, o el del intento que este repite."""
    return int(t.user_attrs.get(RETRY_OF, t.number))


def trial_seed(trial):
    """Semilla del intento: su número, o el del original si es un reintento. Así un
    reintento repite la misma configuración Y la misma semilla que el intento cortado."""
    return origin(trial)


def is_interrupted(t):
    """Intento cortado por una causa externa (límite de tiempo, cancelación, corte del
    nodo) y marcado así con --recover. No llegó a evaluarse: no cuenta en el presupuesto."""
    return bool(t.user_attrs.get(INTERRUPTED, False))


def budget_trials(study, n_trials):
    """Los primeros n_trials intentos NO interrumpidos, por número: el presupuesto."""
    valid = sorted((t for t in study.trials if not is_interrupted(t)), key=lambda t: t.number)
    return valid[:n_trials], valid[n_trials:]


def write_best(study, algo, scenario, steps, smoke=False, n_trials=TUNE_TRIALS):
    """Guarda el mejor intento DENTRO del presupuesto: los primeros n_trials intentos
    no interrumpidos, por número.

    Los intentos interrumpidos por una causa externa (marcados con --recover) no
    cuentan, porque no llegaron a evaluarse. Los intentos que exceden el presupuesto
    (posibles si varios trabajadores empezaron uno nuevo mientras otros seguían
    corriendo) quedan registrados pero no compiten. Así todos los agentes tienen el
    mismo presupuesto de intentos evaluados. La regla no mira los valores obtenidos."""
    import optuna
    S = optuna.trial.TrialState
    in_budget, over = budget_trials(study, n_trials)
    extra = [t.number for t in over]
    interrupted = [t.number for t in study.trials if is_interrupted(t)]
    done = [t for t in in_budget if t.state == S.COMPLETE]
    if not done:
        print("Aún no hay intentos completos dentro del presupuesto.")
        return
    best = max(done, key=lambda t: t.value)
    states = {s.name: sum(t.state == s for t in in_budget) for s in S}
    edges = edge_flags(best)
    info = dict(algo=algo, scenario=scenario, round=SEARCH_ROUND[algo], tune_steps=steps,
                best_value=best.value, best_trial=best.number, params=best.params, edges=edges,
                trials={k: v for k, v in states.items() if v},
                budget=dict(n_trials=n_trials,
                            rule="mejor entre los primeros n_trials intentos no interrumpidos",
                            trials_in_budget=[t.number for t in in_budget],
                            excluded_trials=extra, interrupted_trials=interrupted,
                            retries={t.number: origin(t) for t in in_budget
                                     if RETRY_OF in t.user_attrs},
                            complete=len(in_budget) == n_trials and all(
                                t.state not in (S.RUNNING, S.WAITING) for t in in_budget)),
                config=run_config(algo, scenario, steps, smoke, best.params,
                                  best.distributions))
    path = TUNING_DIR / f"{algo}_best.json"
    path.write_text(json.dumps(info, indent=2, default=str))
    print(f"Mejor intento #{best.number}: valor = {best.value:.4f} | {best.params}")
    print(f"Intentos por estado (dentro del presupuesto): {info['trials']}")
    if interrupted:
        print(f"Interrumpidos (no cuentan): {interrupted}")
    if edges:
        print("Aviso: el mejor intento quedó en el borde del rango en "
              + ", ".join(f"{k} ({v})" for k, v in edges.items())
              + ". Ver la regla de borde del protocolo.")
    if info["budget"]["retries"]:
        print("Reintentos (intento nuevo <- original): "
              + ", ".join(f"#{a} <- #{b}" for a, b in info["budget"]["retries"].items()))
    if extra:
        print(f"Fuera del presupuesto (registrados, no compiten): {extra}")
    if not info["budget"]["complete"]:
        print(f"Aviso: el presupuesto NO está completo ({len(in_budget)} de {n_trials} intentos, "
              "o alguno sigue en curso). Este best.json es provisional.")
    c = info["config"]["code"]
    if c["commit"] is None:
        print("Aviso: no se pudo leer el commit de git (se guarda sin él).")
    elif c["modified_files"]:
        print(f"Aviso: {c['modified_files']} archivo(s) con cambios sin commit respecto de "
              f"{c['commit'][:8]}; el registro no los identifica.")
    print(f"Guardado en {path}")


def main():
    import optuna
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "ppo", "envelope", "pgmorl"], required=True)
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="urban")
    ap.add_argument("--smoke", action="store_true", help="2 intentos muy cortos")
    ap.add_argument("--report", action="store_true", help="solo informa el estado del estudio")
    ap.add_argument("--recover", action="store_true",
                    help="marca como interrumpidos los intentos que quedaron 'en curso' tras un "
                         "corte y pone en cola su repetición (solo con el trabajo terminado)")
    args = ap.parse_args()

    global TUNING_DIR
    if args.smoke:
        TUNING_DIR = Path("tuning_smoke")
    steps = 300 if args.smoke else TUNE_STEPS
    n_trials = 2 if args.smoke else TUNE_TRIALS

    study = open_study(args.algo, args.scenario)
    S = optuna.trial.TrialState
    if args.recover:
        # Tras un corte externo (límite de tiempo, cancelación), los intentos que
        # estaban corriendo quedan "en curso" para siempre. Se marcan como
        # interrumpidos y fallidos: no cuentan en el presupuesto y la búsqueda los
        # reemplaza. SOLO con el trabajo de ese agente terminado o cancelado: si
        # hubiera trabajadores vivos, se marcarían intentos que siguen corriendo.
        stale = [t for t in study.trials if t.state == S.RUNNING]
        for t in stale:
            study._storage.set_trial_user_attr(t._trial_id, INTERRUPTED, True)
            study._storage.set_trial_state_values(t._trial_id, state=S.FAIL)
        print(f"Intentos marcados como interrumpidos: {[t.number for t in stale] or 'ninguno'}")
        # Reintentos: los interrumpidos que caben en el presupuesto se repiten con los
        # MISMOS hiperparámetros y la misma semilla (como RetryFailedTrialCallback de
        # Optuna), en orden de número. Si faltan más intentos que interrumpidos, el
        # resto lo propone el muestreador como siempre. Es idempotente: los reintentos
        # ya en cola, en curso o terminados cuentan como válidos y no se repiten.
        trials = study.trials
        valid = [t for t in trials if not is_interrupted(t)]
        covered = {origin(t) for t in valid}
        pending = sorted({origin(t) for t in trials if is_interrupted(t)} - covered)
        params = {t.number: t.params for t in trials}
        queued = pending[:max(n_trials - len(valid), 0)]
        for o in queued:
            study.enqueue_trial(params[o], user_attrs={RETRY_OF: o})
        print(f"Reintentos en cola (mismos hiperparámetros y semilla): {queued or 'ninguno'}")
    elif not args.report:
        # Presupuesto: exactamente n_trials intentos evaluados por estudio, sumando
        # todos los trabajadores. Se cuentan también los intentos EN CURSO de los
        # demás trabajadores (si no, el estudio llega a n_trials + K - 1), y los
        # fallidos por el propio entrenamiento (para que la búsqueda siempre termine).
        # No se cuentan los interrumpidos por causas externas (--recover).
        counted = (S.COMPLETE, S.PRUNED, S.FAIL, S.RUNNING)

        def n_counted(st):
            return sum(t.state in counted and not is_interrupted(t) for t in st.trials)

        def stop_when_full(st, _trial):
            if n_counted(st) >= n_trials:
                st.stop()

        if n_counted(study) < n_trials:
            study.optimize(make_objective(args.algo, args.scenario, steps, args.smoke),
                           callbacks=[stop_when_full], catch=(RuntimeError, ValueError))
        else:
            print(f"El estudio ya tiene {n_trials} intentos; este trabajador no inicia otro.")
    write_best(study, args.algo, args.scenario, steps, smoke=args.smoke, n_trials=n_trials)


if __name__ == "__main__":
    main()

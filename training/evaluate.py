"""
Evaluación común de los cuatro agentes (objetivo específico 3).

Carga un agente entrenado y ejecuta sus políticas en los MISMOS episodios de
evaluación (mismas semillas para todos los agentes). Mide, en unidades físicas
y sin descuento, las métricas del episodio completo:

  se_mean      eficiencia espectral media por paso [bps/Hz]
  energy_J     energía total del episodio (propulsión + comunicación) [J]
  ratio        razón del episodio: suma de SE / (energía total / E_ref)

Políticas evaluadas por agente:
  DQN, PPO     una política (acción determinista)
  Envelope     una política por preferencia, en una grilla de preferencias
  PGMORL       las políticas de su frente de Pareto (pgmorl_archive.pt), con la
               normalización de observaciones de su entrenamiento

Ejemplos (desde la raíz de sim-extension):
  python training/evaluate.py --algo dqn --scenario urban --seed 0
  python training/evaluate.py --algo pgmorl --scenario urban --seed 0 --smoke

Evaluar en otra escena un agente ya entrenado (verificación, sin reentrenar):
  python training/evaluate.py --algo envelope --scenario street_canyon --trained-on urban \
      --seed 0 --smoke --max-steps 300
  Los resultados quedan en la carpeta del entrenamiento como
  evaluation_<escenario>.json y trajectories_<escenario>/, sin tocar los originales.

Sensibilidad de Envelope a la cantidad de preferencias (sin reentrenar):
  python training/evaluate.py --algo envelope --scenario simple_street_canyon --seed 0 --weights 21
  Se guarda como evaluation_w21.json y trajectories_w21/; analyze.py --sensitivity lo compara.

Guarda evaluation.json en la carpeta del entrenamiento y, salvo --no-traj, la
trayectoria de cada episodio en trajectories/<política>_seed<semilla>.npz (ver
TRAJ_FIELDS). Las figuras se hacen con scripts/plot_trajectory.py. El análisis entre
agentes y semillas (hipervolumen, punto utópico, pruebas estadísticas) se hace
después, sobre estos archivos.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

# agents debe importarse primero: carga el simulador antes que TensorFlow
from agents import MONO, MULTI                                  # noqa: F401
from hyperparams import ACTION_MODE, DEVICE, SMOKE_MAX_STEPS
from pgmorl_utils import FrozenObsNormalization, load_obs_stats
from sim_extension import adapter
from sim_extension.energy import UAVParams
from sim_extension.envs import make_env
from sim_extension.scenarios import SCENARIOS, get_scenario

EVAL_SEED_BASE = 10_000      # semillas de evaluación, distintas de las de entrenamiento

# Contenido de cada archivo de trayectoria (T = pasos del episodio; el índice 0
# es el estado inicial, antes del primer paso):
#   uav_xy [T+1, 2], uav_z [T+1], uav_vxy [T+1, 2], rx_xy [T+1, N, 2]  posiciones [m], velocidad [m/s]
#   action [T, 2 o 1]   acción del agente (continua en [-1, 1]^2, o índice discreto)
#   se_rx [T, N]        SE de cada receptor [bps/Hz];  se [T] SE agregada
#   speed [T]           rapidez media del paso [m/s];  E_prop, E_comm [T] energía [J]
TRAJ_FIELDS = ("uav_xy", "uav_z", "uav_vxy", "rx_xy", "action",
               "se_rx", "se", "speed", "E_prop", "E_comm")


def _snapshot(u):
    return dict(uav_xy=np.asarray(adapter.get_uav_xy(u), float),
                uav_z=float(adapter.get_uav_z(u)),
                uav_vxy=np.asarray(adapter.get_uav_velocity_xy(u), float),
                rx_xy=np.asarray(adapter.get_receivers_xy(u), float))


# Evaluación principal: estos valores dan evaluation.json. Fijados antes de ver
# resultados; cambiarlos guarda un archivo aparte (ver main).
EVAL_EPISODES = 5           # episodios por política (semillas 10 000 a 10 004)
EVAL_WEIGHTS_ENVELOPE = 11  # preferencias de Envelope: w = 0; 0,1; ...; 1

# ---------------------------------------------------------------------------
# Políticas
# ---------------------------------------------------------------------------
def preference_grid(n):
    """n preferencias igualmente espaciadas para dos objetivos: [w, 1 - w]."""
    return [np.array([w, 1.0 - w], dtype=np.float32) for w in np.linspace(0.0, 1.0, n)]


def pgmorl_actor(net):
    """Acción determinista (media de la política) de una red de PGMORL."""
    import torch
    net.eval()

    def act(obs):
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            if hasattr(net, "actor_mean"):
                a = net.actor_mean(x)
            else:                                   # respaldo: acción muestreada
                a, *_ = net.get_action_and_value(x)
        return np.clip(a.squeeze(0).cpu().numpy(), -1.0, 1.0)

    return act


def load_policies(algo, run_dir, env, n_weights):
    """Lista de (identificador, preferencia o None, función obs -> acción)."""
    if algo in ("dqn", "ppo"):
        from stable_baselines3 import DQN, PPO
        model = (DQN if algo == "dqn" else PPO).load(run_dir / "model.zip", device=DEVICE[algo])
        return [("unica", None, lambda obs: model.predict(obs, deterministic=True)[0])]

    if algo == "envelope":
        from morl_baselines.multi_policy.envelope.envelope import Envelope
        agent = Envelope(env, device=DEVICE[algo], log=False)
        tar = next(run_dir.glob("*.tar"))
        agent.load(str(tar), load_replay_buffer=False)
        return [(f"w={np.round(w, 3).tolist()}", w, (lambda w: lambda obs: agent.eval(obs, w))(w))
                for w in preference_grid(n_weights)]

    if algo == "pgmorl":
        import torch
        items = torch.load(run_dir / "pgmorl_archive.pt", map_location="cpu", weights_only=False)
        return [(f"frente_{i}", np.asarray(it["weights"], dtype=np.float32), pgmorl_actor(it["networks"]))
                for i, it in enumerate(items)]

    raise ValueError(f"Algoritmo desconocido: {algo}")


# ---------------------------------------------------------------------------
# Episodios
# ---------------------------------------------------------------------------
def run_episode(env, act, seed, E_ref, traj_path=None):
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    traj = {k: [] for k in TRAJ_FIELDS} if traj_path else None
    if traj is not None:
        for k, v in _snapshot(u).items():
            traj[k].append(v)
    # Huella de las posiciones iniciales de los receptores: si coincide entre
    # agentes para la misma semilla, los episodios de evaluación son idénticos.
    rx = np.round(adapter.get_receivers_xy(env.unwrapped), 2)
    rx_hash = hashlib.md5(rx.tobytes()).hexdigest()[:8]

    se_sum = e_sum = 0.0
    steps, collided = 0, False
    done = False
    while not done:
        a = act(obs)
        obs, _, terminated, truncated, info = env.step(a)
        if traj is not None:
            for k, v in _snapshot(u).items():
                traj[k].append(v)
            traj["action"].append(np.atleast_1d(np.asarray(a, float)))
            traj["se_rx"].append(np.asarray(info["SE_per_rx"], float))
            for k, src in (("se", "SE"), ("speed", "speed"), ("E_prop", "E_prop"), ("E_comm", "E_comm")):
                traj[k].append(float(info[src]))
        se_sum += info["SE"]
        e_sum += info["E_total"]
        steps += 1
        collided = collided or terminated
        done = terminated or truncated
    if traj is not None:
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(traj_path, seed=seed, dt=float(getattr(env.unwrapped, "dt", np.nan)),
                            **{k: np.asarray(v, dtype=np.float32) for k, v in traj.items()})
    return dict(seed=seed, receivers_hash=rx_hash, steps=steps, collided=bool(collided),
                se_mean=se_sum / steps, energy_J=e_sum, ratio=se_sum / (e_sum / E_ref))


def summarize(episodes):
    keys = ("se_mean", "energy_J", "ratio")
    return {k: float(np.mean([e[k] for e in episodes])) for k in keys} | \
           {k + "_std": float(np.std([e[k] for e in episodes])) for k in keys}


def pareto_front(points):
    """Índices de los puntos no dominados (ambas coordenadas se maximizan)."""
    pts = np.asarray(points)
    keep = []
    for i, p in enumerate(pts):
        dominated = np.any(np.all(pts >= p, axis=1) & np.any(pts > p, axis=1))
        if not dominated:
            keep.append(i)
    return keep


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=MONO + MULTI, required=True)
    ap.add_argument("--scenario", choices=list(SCENARIOS), required=True)
    ap.add_argument("--seed", type=int, default=0, help="semilla del ENTRENAMIENTO a evaluar")
    ap.add_argument("--episodes", type=int, default=EVAL_EPISODES, help="episodios por política")
    ap.add_argument("--weights", type=int, default=EVAL_WEIGHTS_ENVELOPE,
                    help="preferencias para Envelope")
    ap.add_argument("--smoke", action="store_true", help="evalúa results_smoke/ con episodios cortos")
    ap.add_argument("--no-traj", action="store_true", help="no guarda las trayectorias")
    ap.add_argument("--trained-on", choices=list(SCENARIOS), default=None,
                    help="escenario en que se entrenó el agente (por defecto, --scenario)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="pasos por episodio de evaluación (por defecto, los del escenario; "
                         "con --smoke, SMOKE_MAX_STEPS)")
    args = ap.parse_args()

    if args.smoke:
        args.episodes, args.weights = min(args.episodes, 2), min(args.weights, 3)
    root = Path("results_smoke" if args.smoke else "results")
    trained_on = args.trained_on or args.scenario
    run_dir = root / trained_on / args.algo / f"seed{args.seed}"
    cross = trained_on != args.scenario          # evaluación en otra escena
    suffix = f"_{args.scenario}" if cross else ""
    # Una evaluación con otra cantidad de preferencias (Envelope) o de episodios es
    # un análisis adicional (por ejemplo, de sensibilidad): se guarda aparte, como
    # evaluation_w21.json o evaluation_e20.json, sin tocar evaluation.json.
    if not args.smoke:
        if args.algo == "envelope" and args.weights != EVAL_WEIGHTS_ENVELOPE:
            suffix += f"_w{args.weights}"
        if args.episodes != EVAL_EPISODES:
            suffix += f"_e{args.episodes}"
    max_steps = args.max_steps or (SMOKE_MAX_STEPS if args.smoke else None)

    sc = get_scenario(args.scenario)
    E_ref = UAVParams().P_hover * sc.dt
    env = make_env(args.scenario, reward="vector", action_mode=ACTION_MODE[args.algo],
                   max_steps=max_steps)
    if args.algo == "pgmorl":
        stats, eps = load_obs_stats(run_dir / "pgmorl_obs_norm.npz")
        env = FrozenObsNormalization(env, stats, eps)
    policies = load_policies(args.algo, run_dir, env, args.weights)
    seeds = [EVAL_SEED_BASE + i for i in range(args.episodes)]
    print(f"{args.algo}: {len(policies)} política(s) x {len(seeds)} episodio(s)")

    results = []
    for pid, w, act in policies:
        t0 = time.time()
        tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", pid).strip("_")
        episodes = [run_episode(env, act, s, E_ref,
                                None if args.no_traj else
                                run_dir / f"trajectories{suffix}" / f"{tag}_seed{s}.npz")
                    for s in seeds]
        summary = summarize(episodes)
        results.append(dict(policy=pid, weights=None if w is None else np.asarray(w).tolist(),
                            summary=summary, episodes=episodes))
        print(f"  {pid:28s} SE = {summary['se_mean']:.3f} bps/Hz | "
              f"E = {summary['energy_J'] / 1000:.2f} kJ | razón = {summary['ratio']:.1f} | "
              f"{time.time() - t0:.0f} s")

    points = [[r["summary"]["se_mean"], -r["summary"]["energy_J"]] for r in results]
    front = pareto_front(points)
    out = dict(algo=args.algo, scenario=args.scenario, trained_on=trained_on,
               max_steps=max_steps, train_seed=args.seed,
               n_weights=args.weights if args.algo == "envelope" else None,
               eval_seeds=seeds, smoke=args.smoke, objective_space="[se_mean, -energy_J]",
               policies=results, pareto_indices=front)
    (run_dir / f"evaluation{suffix}.json").write_text(json.dumps(out, indent=2))
    print(f"Frente no dominado: {len(front)} de {len(results)} políticas")
    print(f"Guardado en {run_dir / f'evaluation{suffix}.json'}")
    env.close()


if __name__ == "__main__":
    main()

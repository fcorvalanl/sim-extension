"""
Políticas de referencia: comportamientos fijos, sin aprendizaje, medidos con las
mismas reglas que los agentes (mismo entorno, mismas semillas, misma función
run_episode de evaluate.py). Sirven para interpretar los valores de la búsqueda
y de la evaluación final, y para comprobar que los agentes aprenden algo más
que lo que logra una regla simple.

Políticas (todas con acciones continuas de velocidad, como PPO y PGMORL):
  estacionario     no se mueve (velocidad 0)
  azar             velocidad al azar en cada paso, uniforme en [-1, 1]^2 x v_max
  seguir           va hacia el centro de los receptores y se queda sobre él
  patrulla_<V>     va y vuelve en línea recta por el eje largo del área, a V m/s
  circulo_<V>      vuela en círculo alrededor del centro del área, a V m/s
Con --sweep, patrulla y círculo se miden a varias velocidades (2, 4, 6, 8 y 10 m/s):
eso traza la curva de compromiso SE-energía que se logra sin aprendizaje.

Conjuntos de semillas:
  val   semillas 20 000 y 20 001 (2 episodios): las de la VALIDACIÓN de la búsqueda.
        Sus razones se comparan directamente con los valores de tune.py.
  eval  semillas 10 000 a 10 004 (5 episodios): las de la EVALUACIÓN FINAL.
        Se comparan con evaluation.json de los agentes (analyze.py --baselines).

Uso, desde la raíz de sim-extension (en el escritorio, ~3-4 h con --sweep y ambos conjuntos):
  python scripts/baselines.py --scenario simple_street_canyon --sweep
  python scripts/baselines.py --policies estacionario azar --sets val     # prueba corta
Resultados: results/<escenario>/baselines/<política>/evaluation_<conjunto>.json
(mismo formato que evaluation.json) y una tabla en analysis/<escenario>/baselines_<conjunto>.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

# evaluate importa agents, que carga el simulador antes que TensorFlow
from evaluate import EVAL_EPISODES, EVAL_SEED_BASE, run_episode   # noqa: E402
from hyperparams import VAL_EPISODES_MONO, VAL_SEED_BASE           # noqa: E402
from sim_extension import adapter                                  # noqa: E402
from sim_extension.energy import UAVParams                         # noqa: E402
from sim_extension.envs import make_env                            # noqa: E402
from sim_extension.scenarios import get_scenario                   # noqa: E402

SEED_SETS = {"val": (VAL_SEED_BASE, VAL_EPISODES_MONO), "eval": (EVAL_SEED_BASE, EVAL_EPISODES)}
SWEEP_SPEEDS = (2.0, 4.0, 6.0, 8.0, 10.0)


# ---------------------------------------------------------------------------
# Políticas. Cada una recibe el entorno y devuelve la acción en [-1, 1]^2:
# la velocidad horizontal deseada en el marco del mundo, dividida por v_max
# (la misma acción que usan PPO y PGMORL; VelocityAction mantiene la altura).
# ---------------------------------------------------------------------------
class Policy:
    def __init__(self, name, v_max, area, dt):
        self.name, self.v_max, self.area, self.dt = name, v_max, area, dt
        x0, x1, y0, y1 = area
        self.center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        self.half = np.array([(x1 - x0) / 2, (y1 - y0) / 2])

    def reset(self, seed):
        pass

    def velocity(self, uav_xy, rx_xy):
        raise NotImplementedError

    def to_action(self, v):
        """Velocidad deseada [m/s] -> acción normalizada, con |v| <= v_max."""
        v = np.asarray(v, float)
        n = np.linalg.norm(v)
        if n > self.v_max:
            v = v / n * self.v_max
        return (v / self.v_max).astype(np.float32)

    def toward(self, uav_xy, target, speed):
        """Velocidad hacia target a `speed`, sin pasarse en un paso."""
        d = np.asarray(target, float) - uav_xy
        dist = np.linalg.norm(d)
        if dist < 1e-6:
            return np.zeros(2)
        return d / dist * min(speed, dist / self.dt)


class Hover(Policy):
    def velocity(self, uav_xy, rx_xy):
        return np.zeros(2)


class Random(Policy):
    def reset(self, seed):
        self.rng = np.random.default_rng(seed)

    def velocity(self, uav_xy, rx_xy):
        return self.rng.uniform(-1, 1, 2) * self.v_max


class FollowReceivers(Policy):
    """Va hacia el centroide de los receptores a la velocidad máxima y se queda encima."""
    def velocity(self, uav_xy, rx_xy):
        return self.toward(uav_xy, np.mean(rx_xy, axis=0), self.v_max)


class Patrol(Policy):
    """Ida y vuelta en línea recta por el eje largo del área, a velocidad constante."""
    def __init__(self, name, v_max, area, dt, speed, margin=10.0):
        super().__init__(name, v_max, area, dt)
        self.speed = speed
        axis = 0 if self.half[0] >= self.half[1] else 1
        off = np.zeros(2)
        off[axis] = max(self.half[axis] - margin, 1.0)
        self.ends = [self.center - off, self.center + off]

    def reset(self, seed):
        self.k = 1

    def velocity(self, uav_xy, rx_xy):
        if np.linalg.norm(self.ends[self.k] - uav_xy) <= max(self.speed * self.dt, 1.0):
            self.k = 1 - self.k                       # llegó al extremo: da la vuelta
        return self.toward(uav_xy, self.ends[self.k], self.speed)


class Circle(Policy):
    """Círculo alrededor del centro del área, a velocidad constante.

    Si está lejos del círculo, va al punto más cercano de él; si está sobre él,
    apunta al punto del círculo que queda un paso más adelante (avance angular
    = rapidez / radio x dt). Así recorre el círculo con el radio pedido."""
    def __init__(self, name, v_max, area, dt, speed, radius=None):
        super().__init__(name, v_max, area, dt)
        self.speed = speed
        self.radius = radius or 0.5 * float(self.half.min())

    def velocity(self, uav_xy, rx_xy):
        r_vec = uav_xy - self.center
        r = np.linalg.norm(r_vec)
        theta = np.arctan2(r_vec[1], r_vec[0]) if r > 1e-3 else 0.0
        if abs(r - self.radius) > self.speed * self.dt:      # todavía no llega al círculo
            target = self.center + self.radius * np.array([np.cos(theta), np.sin(theta)])
        else:                                                # sobre el círculo: avanza (antihorario)
            theta += self.speed * self.dt / self.radius
            target = self.center + self.radius * np.array([np.cos(theta), np.sin(theta)])
        d = target - uav_xy
        n = np.linalg.norm(d)
        return np.zeros(2) if n < 1e-9 else d / n * min(self.speed, n / self.dt)


def build_policies(names, sweep, v_max, area, dt, radius):
    pols = []
    for n in names:
        if n == "estacionario":
            pols.append(Hover(n, v_max, area, dt))
        elif n == "azar":
            pols.append(Random(n, v_max, area, dt))
        elif n == "seguir":
            pols.append(FollowReceivers(n, v_max, area, dt))
        elif n in ("patrulla", "circulo"):
            for V in (SWEEP_SPEEDS if sweep else (v_max,)):
                cls = Patrol if n == "patrulla" else Circle
                kw = {} if n == "patrulla" else {"radius": radius}
                pols.append(cls(f"{n}_{V:g}", v_max, area, dt, speed=V, **kw))
        else:
            raise SystemExit(f"Política desconocida: {n}")
    return pols


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="simple_street_canyon")
    ap.add_argument("--policies", nargs="+",
                    default=["estacionario", "azar", "seguir", "patrulla", "circulo"])
    ap.add_argument("--sweep", action="store_true",
                    help="patrulla y círculo a 2, 4, 6, 8 y 10 m/s (si no, solo a v_max)")
    ap.add_argument("--sets", nargs="+", default=["val", "eval"], choices=list(SEED_SETS))
    ap.add_argument("--radius", type=float, default=None,
                    help="radio del círculo [m] (por defecto, la mitad del semieje corto del área)")
    ap.add_argument("--no-traj", action="store_true", help="no guarda las trayectorias")
    args = ap.parse_args()

    sc = get_scenario(args.scenario)
    E_ref = UAVParams().P_hover * sc.dt
    env = make_env(args.scenario, reward="vector", action_mode="continuous")
    u = env.unwrapped
    env.reset(seed=0)
    area = sc.area or adapter.get_scene_area(u)
    pols = build_policies(args.policies, args.sweep, sc.v_max, area, sc.dt, args.radius)
    print(f"Escenario {args.scenario} | área {np.round(area, 1).tolist()} | v_max {sc.v_max} m/s | "
          f"{len(pols)} políticas x conjuntos {args.sets}")

    out_root = ROOT / "results" / args.scenario / "baselines"
    for set_name in args.sets:
        base, n_eps = SEED_SETS[set_name]
        seeds = [base + i for i in range(n_eps)]
        rows = []
        for p in pols:
            t0 = time.time()

            def act(obs, p=p):
                return p.to_action(p.velocity(np.asarray(adapter.get_uav_xy(u), float),
                                              np.asarray(adapter.get_receivers_xy(u), float)))

            episodes = []
            for s in seeds:
                p.reset(s)
                traj = None if args.no_traj else (
                    out_root / p.name / f"trajectories_{set_name}" / f"seed{s}.npz")
                episodes.append(run_episode(env, act, s, E_ref, traj))
            summ = {k: float(np.mean([e[k] for e in episodes]))
                    for k in ("se_mean", "energy_J", "ratio")}
            summ |= {k + "_std": float(np.std([e[k] for e in episodes]))
                     for k in ("se_mean", "energy_J", "ratio")}
            d = out_root / p.name
            d.mkdir(parents=True, exist_ok=True)
            (d / f"evaluation_{set_name}.json").write_text(json.dumps(dict(
                algo="baseline", policy=p.name, scenario=args.scenario, seed_set=set_name,
                eval_seeds=seeds, objective_space="[se_mean, -energy_J]",
                policies=[dict(policy=p.name, weights=None, summary=summ, episodes=episodes)],
                pareto_indices=[0]), indent=2))
            rows.append(dict(politica=p.name, se_media=round(summ["se_mean"], 4),
                             energia_kJ=round(summ["energy_J"] / 1000, 3),
                             energia_norm_por_paso=round(summ["energy_J"] / E_ref / sc.max_steps, 4),
                             razon=round(summ["ratio"], 4), razon_std=round(summ["ratio_std"], 4),
                             colisiones=sum(e["collided"] for e in episodes)))
            print(f"[{set_name}] {p.name:14s} SE = {summ['se_mean']:.3f} | E = {summ['energy_J']/1000:.2f} kJ "
                  f"| razón = {summ['ratio']:.3f} ± {summ['ratio_std']:.3f} | {time.time() - t0:.0f} s",
                  flush=True)
        out_csv = ROOT / "analysis" / args.scenario / f"baselines_{set_name}.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"Tabla: {out_csv}\n")
    env.close()


if __name__ == "__main__":
    main()

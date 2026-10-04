"""
Análisis comparativo de los cuatro agentes (objetivo específico 3).
 
Lee los evaluation.json de todos los agentes y semillas de un escenario y
calcula, en el espacio de objetivos [eficiencia espectral, energía]:
 
  1. Hipervolumen del frente de cada entrenamiento.
  2. Distancia euclidiana al punto utópico.
  3. Dominancia: qué puntos mono-objetivo quedan dominados por los frentes MORL.
  4. Pruebas estadísticas entre agentes (Mann-Whitney U y tamaño de efecto A12).
  5. Políticas casi inmóviles: energía >= 99 % de la de vuelo estacionario
     (velocidad media bajo ~1,5 m/s). Un agente que no aprendió a moverse
     aparece como un punto en hover y puede quedar dominado sin que eso diga
     nada del enfoque; por eso se marca explícitamente.
 
Normalización: cada objetivo se lleva a [0, 1] con el mejor y el peor valor
observados entre TODOS los agentes y semillas del escenario, y se orienta para
maximizar (1 = mejor). Así ningún objetivo pesa más por sus unidades.
  - Punto utópico: (1, 1), la mejor eficiencia y la menor energía observadas.
  - Punto de referencia del hipervolumen: (-0,1; -0,1), un 10 % peor que el
    peor valor observado, para que los puntos extremos también aporten.
 
Ejemplo (desde la raíz de sim-extension):
  python training/analyze.py --scenario urban
  python training/analyze.py --scenario urban --smoke
Guarda tablas y una figura en analysis/<escenario>/ (o analysis_smoke/).
"""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
 
import numpy as np
 
ALGOS = ("dqn", "ppo", "envelope", "pgmorl")
MONO, MULTI = ("dqn", "ppo"), ("envelope", "pgmorl")
PAIRS = [("dqn", "envelope"), ("ppo", "pgmorl")]      # misma clase de acción
HV_REF = np.array([-0.1, -0.1])
HOVER_FRACTION = 0.99       # energía / energía de hover a partir de la cual se marca
UTOPIA = np.array([1.0, 1.0])
 
 
# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------
def hover_energy_per_step(scenario):
    """Energía de un paso en vuelo estacionario [J]: propulsión + comunicación."""
    from sim_extension.energy import UAVParams, dbm_to_w
    from sim_extension.scenarios import get_scenario
    sc, p = get_scenario(scenario), UAVParams()
    return (p.P_hover + dbm_to_w(sc.tx_power_dbm) + p.P_circ) * sc.dt
 
 
def hover_fraction(policy, e_step):
    """Energía medida / energía de hover en la misma cantidad de pasos."""
    return float(np.mean([ep["energy_J"] / (e_step * ep["steps"]) for ep in policy["episodes"]]))
 
 
def load_runs(root, scenario):
    """Lista de entrenamientos: algo, semilla y puntos (se_mean, energy_J) de su frente."""
    e_step = hover_energy_per_step(scenario)
    runs = []
    for algo in ALGOS:
        for path in sorted((root / scenario / algo).glob("seed*/evaluation.json")):
            data = json.loads(path.read_text())
            pols = data["policies"]
            front = [pols[i] for i in data["pareto_indices"]]
            runs.append(dict(
                algo=algo, seed=data["train_seed"],
                points=np.array([[p["summary"]["se_mean"], p["summary"]["energy_J"]] for p in front]),
                ratios=[p["summary"]["ratio"] for p in front],
                n_policies=len(pols),
                hover_all=sum(hover_fraction(p, e_step) >= HOVER_FRACTION for p in pols),
                hover_front=sum(hover_fraction(p, e_step) >= HOVER_FRACTION for p in front)))
    return runs
 
 
# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def normalizer(runs):
    allp = np.vstack([r["points"] for r in runs])
    se_min, se_max = allp[:, 0].min(), allp[:, 0].max()
    e_min, e_max = allp[:, 1].min(), allp[:, 1].max()
    se_rng = max(se_max - se_min, 1e-12)
    e_rng = max(e_max - e_min, 1e-12)
 
    def norm(points):
        p = np.atleast_2d(points)
        return np.column_stack([(p[:, 0] - se_min) / se_rng, (e_max - p[:, 1]) / e_rng])
 
    bounds = dict(se_min=se_min, se_max=se_max, energy_min_J=e_min, energy_max_J=e_max)
    return norm, bounds
 
 
def non_dominated(points):
    """Puntos no dominados (se maximizan ambas coordenadas)."""
    p = np.asarray(points)
    keep = [i for i, a in enumerate(p)
            if not np.any(np.all(p >= a, axis=1) & np.any(p > a, axis=1))]
    return p[keep]
 
 
def hypervolume_2d(points, ref=HV_REF):
    """Área dominada por el frente y acotada por el punto de referencia (2 objetivos)."""
    p = non_dominated(points)
    p = p[np.all(p > ref, axis=1)]
    if len(p) == 0:
        return 0.0
    p = p[np.argsort(-p[:, 0])]             # f1 descendente -> f2 ascendente
    hv, prev_f2 = 0.0, ref[1]
    for f1, f2 in p:
        hv += (f1 - ref[0]) * (f2 - prev_f2)
        prev_f2 = f2
    return float(hv)
 
 
def utopia_distance(points):
    return float(np.min(np.linalg.norm(np.atleast_2d(points) - UTOPIA, axis=1)))
 
 
def dominates(a, b):
    return bool(np.all(a >= b) and np.any(a > b))
 
 
def a12(x, y):
    """Vargha-Delaney A12: probabilidad de que un valor de x supere a uno de y."""
    x, y = np.asarray(x), np.asarray(y)
    gt = sum((xi > yi) for xi in x for yi in y)
    eq = sum((xi == yi) for xi in x for yi in y)
    return (gt + 0.5 * eq) / (len(x) * len(y))
 
 
def mann_whitney(x, y):
    from scipy.stats import mannwhitneyu
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    return float(mannwhitneyu(x, y, alternative="two-sided", method="exact").pvalue)
 
 
# ---------------------------------------------------------------------------
# Salidas
# ---------------------------------------------------------------------------
def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
 
 
def plot(runs, norm, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(dqn="tab:blue", ppo="tab:orange", envelope="tab:green", pgmorl="tab:red")
    fig, ax = plt.subplots(figsize=(7, 5))
    for algo in ALGOS:
        first = True
        for r in (r for r in runs if r["algo"] == algo):
            p = r["points"][np.argsort(r["points"][:, 1])]
            style = "o" if algo in MONO else "o-"
            ax.plot(p[:, 1] / 1000, p[:, 0], style, color=colors[algo], alpha=0.7,
                    label=algo.upper() if first else None)
            first = False
    ax.set_xlabel("Energía por episodio [kJ] (menor es mejor)")
    ax.set_ylabel("Eficiencia espectral media [bps/Hz] (mayor es mejor)")
    ax.set_title("Frentes por agente y semilla")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="urban")
    ap.add_argument("--smoke", action="store_true", help="analiza results_smoke/")
    args = ap.parse_args()
 
    root = Path("results_smoke" if args.smoke else "results")
    out = Path("analysis_smoke" if args.smoke else "analysis") / args.scenario
    out.mkdir(parents=True, exist_ok=True)
 
    runs = load_runs(root, args.scenario)
    if not runs:
        raise SystemExit(f"No hay evaluation.json en {root / args.scenario}")
    norm, bounds = normalizer(runs)
 
    # 1-2. Métricas por entrenamiento
    per_run = []
    for r in runs:
        z = norm(r["points"])
        r["norm"] = z
        per_run.append(dict(algo=r["algo"], seed=r["seed"], policies=r["n_policies"],
                            front_size=len(r["points"]),
                            hypervolume=round(hypervolume_2d(z), 6),
                            utopia_distance=round(utopia_distance(z), 6),
                            best_se=round(float(r["points"][:, 0].max()), 6),
                            min_energy_kJ=round(float(r["points"][:, 1].min()) / 1000, 6),
                            best_ratio=round(float(max(r["ratios"])), 6),
                            hover_policies=f'{r["hover_all"]}/{r["n_policies"]}',
                            hover_in_front=f'{r["hover_front"]}/{len(r["points"])}'))
    write_csv(out / "per_run.csv", per_run)
 
    # 3. Dominancia: cada punto mono-objetivo frente a cada frente MORL
    dom_rows = []
    multi_runs = [r for r in runs if r["algo"] in MULTI]
    union_front = non_dominated(np.vstack([r["norm"] for r in multi_runs])) if multi_runs else None
    for m in (r for r in runs if r["algo"] in MONO):
        point = m["norm"][0]
        row = dict(mono=m["algo"], seed=m["seed"])
        for algo in MULTI:
            fronts = [r for r in multi_runs if r["algo"] == algo]
            n_dom = sum(any(dominates(q, point) for q in r["norm"]) for r in fronts)
            row[f"dominated_by_{algo}"] = f"{n_dom}/{len(fronts)}"
        row["dominated_by_union_morl"] = (union_front is not None and
                                          any(dominates(q, point) for q in union_front))
        dom_rows.append(row)
    write_csv(out / "dominance.csv", dom_rows)
 
    # 4. Comparaciones estadísticas entre agentes
    def values(algo, key):
        return [r[key] for r in per_run if r["algo"] == algo]
 
    comp_rows = []
    for a, b in PAIRS + [p for p in combinations(ALGOS, 2) if p not in PAIRS]:
        for key, better in (("hypervolume", "mayor"), ("utopia_distance", "menor")):
            x, y = values(a, key), values(b, key)
            if not x or not y:
                continue
            comp_rows.append(dict(
                metric=key, better=better, agent_a=a, agent_b=b,
                n_a=len(x), n_b=len(y),
                mean_a=round(float(np.mean(x)), 6), std_a=round(float(np.std(x)), 6),
                mean_b=round(float(np.mean(y)), 6), std_b=round(float(np.std(y)), 6),
                p_mann_whitney=round(mann_whitney(x, y), 6),
                a12=round(a12(x, y), 4),
                same_action_type=(a, b) in PAIRS))
    write_csv(out / "comparisons.csv", comp_rows)
 
    (out / "normalization.json").write_text(json.dumps(
        dict(bounds={k: float(v) for k, v in bounds.items()},
             hv_reference=HV_REF.tolist(), utopia=UTOPIA.tolist()), indent=2))
    plot(runs, norm, out / "fronts.png")
 
    # Resumen en pantalla
    print(f"Escenario: {args.scenario} | entrenamientos: {len(runs)}")
    print(f"Normalización: SE [{bounds['se_min']:.3f}, {bounds['se_max']:.3f}] bps/Hz | "
          f"energía [{bounds['energy_min_J'] / 1000:.2f}, {bounds['energy_max_J'] / 1000:.2f}] kJ\n")
    print(f"{'agente':9s} {'n':>2s} {'hipervolumen':>17s} {'dist. utópico':>17s}")
    for algo in ALGOS:
        hv, du = values(algo, "hypervolume"), values(algo, "utopia_distance")
        if hv:
            print(f"{algo:9s} {len(hv):2d} {np.mean(hv):8.4f} ± {np.std(hv):6.4f} "
                  f"{np.mean(du):8.4f} ± {np.std(du):6.4f}")
    print()
    for row in dom_rows:
        print(f"{row['mono'].upper()} semilla {row['seed']}: dominado por Envelope "
              f"{row['dominated_by_envelope']}, por PGMORL {row['dominated_by_pgmorl']}, "
              f"por el frente MORL conjunto: {'sí' if row['dominated_by_union_morl'] else 'no'}")
    quietos = [r for r in runs if r["hover_all"] > 0]
    if quietos:
        print("\nPolíticas casi inmóviles (energía >= 99 % de la de vuelo estacionario):")
        for r in quietos:
            print(f"  {r['algo'].upper()} semilla {r['seed']}: {r['hover_all']} de "
                  f"{r['n_policies']} políticas ({r['hover_front']} en su frente). "
                  "Revisar si el agente aprendió a desplazarse.")
    n_seeds = max(len(values(a, "hypervolume")) for a in ALGOS)
    if n_seeds < 5:
        from math import comb
        if n_seeds < 2:
            motivo = "no se pueden hacer pruebas estadísticas"
        else:
            motivo = (f"el menor valor p posible de Mann-Whitney es "
                      f"{2 / comb(2 * n_seeds, n_seeds):.3f}")
        print(f"\nAviso: con {n_seeds} semilla(s) por agente, {motivo}. "
              "Se recomiendan al menos 5.")
    print(f"\nTablas y figura en {out}/")
 
 
if __name__ == "__main__":
    main()

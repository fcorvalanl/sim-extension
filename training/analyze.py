"""
Análisis comparativo de los cuatro agentes (objetivo específico 3).

Lee los evaluation.json de todos los agentes y semillas de un escenario y
calcula, en el espacio de objetivos [eficiencia espectral, energía]:

  1. Hipervolumen del frente de cada entrenamiento.
  2. Distancia euclidiana al punto utópico.
  3. Dominancia: qué puntos mono-objetivo quedan dominados por los frentes MORL.
  3b. Utilidad esperada (EUM): para cada preferencia w de una grilla uniforme, la
     mejor utilidad lineal w·z entre las políticas del agente, promediada sobre w.
     Hayes et al. (2022, sección 8.2) la recomiendan para comparar algoritmos porque
     mide directamente la utilidad para el usuario. Aquí importa además porque varía
     poco con la cantidad de puntos del frente, y el de Envelope tiene tantos puntos
     como preferencias se evalúen.
  4. Pruebas estadísticas entre agentes (Mann-Whitney U y tamaño de efecto A12),
     con valores p corregidos por Holm (1979) dentro de cada métrica, en dos familias:
     las 2 comparaciones principales del diseño (DQN-Envelope y PPO-PGMORL, mismo
     tipo de acción) y las 4 exploratorias.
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
  python training/analyze.py --scenario simple_street_canyon
  python training/analyze.py --scenario simple_street_canyon --smoke
  python training/analyze.py --scenario simple_street_canyon --sensitivity
    --sensitivity agrega la comparación de Envelope evaluado con otra cantidad de
    preferencias (evaluation_w<N>.json, de evaluate.py --weights N) frente a la
    evaluación principal de 11, con la misma normalización.
  python training/analyze.py --scenario simple_street_canyon --baselines
    --baselines agrega las políticas de referencia (scripts/baselines.py, conjunto
    eval): sus métricas con la MISMA normalización de los agentes (no la cambian),
    el frente formado solo por ellas, y si cada agente lo supera o queda dominado.
Guarda tablas y una figura en analysis/<escenario>/ (o analysis_smoke/).
"""
import argparse
import csv
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np

ALGOS = ("dqn", "ppo", "envelope", "pgmorl")
MONO, MULTI = ("dqn", "ppo"), ("envelope", "pgmorl")
PAIRS = [("dqn", "envelope"), ("ppo", "pgmorl")]      # misma clase de acción
HV_REF = np.array([-0.1, -0.1])
HOVER_FRACTION = 0.99       # energía / energía de hover a partir de la cual se marca
UTOPIA = np.array([1.0, 1.0])
EUM_WEIGHTS = 101           # preferencias de la grilla de la utilidad esperada (paso 0,01)


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------
def hover_energy_per_step(scenario):
    """Energía de un paso en vuelo estacionario [J]: propulsión + comunicación."""
    from sim_extension.energy import UAVParams, dbm_to_w, hover_step_energy
    from sim_extension.scenarios import get_scenario
    sc = get_scenario(scenario)
    return hover_step_energy(UAVParams(P_tx=dbm_to_w(sc.tx_power_dbm)), sc.dt)


def hover_fraction(policy, e_step):
    """Energía medida / energía de hover en la misma cantidad de pasos."""
    return float(np.mean([ep["energy_J"] / (e_step * ep["steps"]) for ep in policy["episodes"]]))


def load_runs(root, scenario, algos=ALGOS, name="evaluation.json"):
    """Lista de entrenamientos: algo, semilla y puntos (se_mean, energy_J) de su frente."""
    e_step = hover_energy_per_step(scenario)
    runs = []
    for algo in algos:
        for path in sorted((root / scenario / algo).glob(f"seed*/{name}")):
            data = json.loads(path.read_text())
            pols = data["policies"]
            front = [pols[i] for i in data["pareto_indices"]]
            runs.append(dict(
                algo=algo, seed=data["train_seed"],
                points=np.array([[p["summary"]["se_mean"], p["summary"]["energy_J"]] for p in front]),
                ratios=[p["summary"]["ratio"] for p in front],
                n_policies=len(pols), file=path.name,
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


def expected_utility(points, n=EUM_WEIGHTS):
    """Utilidad esperada (EUM) con utilidad lineal y preferencias uniformes en [0, 1].

    Para cada w = [w, 1 - w] se toma la mejor política del agente, max_p w·z_p, y se
    promedia sobre la grilla. Con una sola política (DQN, PPO) es la utilidad de esa
    política promediada sobre las preferencias."""
    z = np.atleast_2d(points)
    ws = np.linspace(0.0, 1.0, n)
    W = np.column_stack([ws, 1.0 - ws])
    return float(np.mean(np.max(W @ z.T, axis=1)))


def holm(pvalues):
    """Corrección de Holm-Bonferroni (controla el error de familia). Ignora los NaN."""
    p = np.asarray(pvalues, dtype=float)
    idx = [i for i in np.argsort(p) if not np.isnan(p[i])]
    m, out, running = len(idx), np.full(len(p), np.nan), 0.0
    for k, i in enumerate(idx):
        running = max(running, min(1.0, (m - k) * p[i]))
        out[i] = running
    return out.tolist()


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


def plot(runs, norm, out_png, baselines=None):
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
    for b in baselines or []:
        e, se = float(b["point"][0, 1]) / 1000, float(b["point"][0, 0])
        ax.plot(e, se, "s", color="0.45", markersize=5,
                label="Referencias" if b is baselines[0] else None)
        ax.annotate(b["name"], (e, se), fontsize=6, color="0.35",
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Energía por episodio [kJ] (menor es mejor)")
    ax.set_ylabel("Eficiencia espectral media [bps/Hz] (mayor es mejor)")
    ax.set_title("Frentes por agente y semilla")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def load_baselines(root, scenario, set_name="eval"):
    """Políticas de referencia: nombre, punto (se_mean, energy_J) y razón."""
    out = []
    for path in sorted((root / scenario / "baselines").glob(f"*/evaluation_{set_name}.json")):
        d = json.loads(path.read_text())
        s = d["policies"][0]["summary"]
        out.append(dict(name=d["policy"], point=np.array([[s["se_mean"], s["energy_J"]]]),
                        ratio=s["ratio"]))
    return out


def baseline_rows(baselines, runs, norm):
    """Métricas de cada referencia y comparación de cada agente con el frente de referencias.

    La normalización es la de los agentes: las referencias no cambian sus métricas.
    Si una referencia queda fuera de los límites observados, su valor normalizado sale
    de [0, 1]; eso es correcto (es peor o mejor que todo lo que lograron los agentes)."""
    per_base = []
    for b in baselines:
        z = norm(b["point"])
        per_base.append(dict(baseline=b["name"], se_mean=round(float(b["point"][0, 0]), 6),
                             energy_kJ=round(float(b["point"][0, 1]) / 1000, 6),
                             ratio=round(float(b["ratio"]), 6),
                             hypervolume=round(hypervolume_2d(z), 6),
                             utopia_distance=round(utopia_distance(z), 6),
                             expected_utility=round(expected_utility(z), 6)))
    zb = norm(np.vstack([b["point"] for b in baselines]))
    front_b = non_dominated(zb)
    hv_b, eu_b = hypervolume_2d(front_b), expected_utility(front_b)
    vs = []
    for r in runs:
        z = r["norm"]
        dominated = sum(any(dominates(q, p) for q in front_b) for p in z)
        beats = sum(any(dominates(p, q) for p in z) for q in front_b)
        vs.append(dict(algo=r["algo"], seed=r["seed"],
                       hv_agent=round(hypervolume_2d(z), 6), hv_baselines_front=round(hv_b, 6),
                       eum_agent=round(expected_utility(z), 6), eum_baselines_front=round(eu_b, 6),
                       agent_points_dominated_by_baselines=f"{dominated}/{len(z)}",
                       baselines_front_points_dominated_by_agent=f"{beats}/{len(front_b)}",
                       best_ratio_agent=round(float(max(r["ratios"])), 6),
                       best_ratio_baselines=round(float(max(b["ratio"] for b in baselines)), 6)))
    return per_base, vs, front_b


def sensitivity_rows(root, scenario, runs, norm):
    """Envelope evaluado con N preferencias frente a la evaluación principal (11).

    Usa la normalización de la evaluación principal, para que los valores sean
    comparables con los de per_run.csv. Si los puntos nuevos superan los límites
    observados, quedan fuera de [0, 1]: es correcto y se nota en el cambio."""
    base = {r["seed"]: r for r in runs if r["algo"] == "envelope"}
    rows = []
    names = sorted({p.name for p in (root / scenario / "envelope").glob("seed*/evaluation_w*.json")
                    if re.fullmatch(r"evaluation_w\d+\.json", p.name)})   # no evaluation_w21_e20.json
    for name in names:                                 # una vez por cantidad de preferencias
        alt = load_runs(root, scenario, algos=("envelope",), name=name)
        for r in alt:
            b = base.get(r["seed"])
            if b is None:
                continue
            zb, za = norm(b["points"]), norm(r["points"])
            hb, ha = hypervolume_2d(zb), hypervolume_2d(za)
            eb, ea = expected_utility(zb), expected_utility(za)
            rows.append(dict(
                seed=r["seed"], weights_base=b["n_policies"], weights=r["n_policies"],
                front_base=len(b["points"]), front=len(r["points"]),
                hv_base=round(hb, 6), hv=round(ha, 6),
                hv_change_pct=round(100 * (ha - hb) / hb, 2) if hb else float("nan"),
                eum_base=round(eb, 6), eum=round(ea, 6),
                eum_change_pct=round(100 * (ea - eb) / eb, 2) if eb else float("nan")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="simple_street_canyon")
    ap.add_argument("--smoke", action="store_true", help="analiza results_smoke/")
    ap.add_argument("--baselines", action="store_true",
                    help="incluye las políticas de referencia (scripts/baselines.py, conjunto eval)")
    ap.add_argument("--sensitivity", action="store_true",
                    help="compara Envelope con evaluation_w<N>.json (otra cantidad de preferencias)")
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
                            expected_utility=round(expected_utility(z), 6),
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
        for key, better in (("hypervolume", "mayor"), ("utopia_distance", "menor"),
                            ("expected_utility", "mayor")):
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
    # Holm dentro de cada métrica y familia: las 2 comparaciones principales (mismo tipo
    # de acción: DQN-Envelope, PPO-PGMORL) se corrigen entre sí; las otras 4 son
    # exploratorias y se corrigen aparte. Con 5 contra 5 semillas el menor p exacto es
    # 0,0079: con m = 2 queda en 0,016 y con m = 4 en 0,032.
    for key in {r["metric"] for r in comp_rows}:
        for primary in (True, False):
            rows = [r for r in comp_rows if r["metric"] == key and r["same_action_type"] == primary]
            for r, ph in zip(rows, holm([r["p_mann_whitney"] for r in rows])):
                r["family"] = "principal" if primary else "exploratoria"
                r["p_holm"] = round(ph, 6)
    write_csv(out / "comparisons.csv", comp_rows)

    # 6. Sensibilidad de Envelope a la cantidad de preferencias evaluadas
    if args.sensitivity:
        sens = sensitivity_rows(root, args.scenario, runs, norm)
        write_csv(out / "envelope_sensitivity.csv", sens)

    (out / "normalization.json").write_text(json.dumps(
        dict(bounds={k: float(v) for k, v in bounds.items()},
             hv_reference=HV_REF.tolist(), utopia=UTOPIA.tolist(),
             eum_weights=EUM_WEIGHTS), indent=2))
    baselines = load_baselines(root, args.scenario) if args.baselines else []
    if args.baselines and baselines:
        base_rows, vs_rows, _ = baseline_rows(baselines, runs, norm)
        write_csv(out / "baselines.csv", base_rows)
        write_csv(out / "agents_vs_baselines.csv", vs_rows)
    plot(runs, norm, out / "fronts.png", baselines)

    # Resumen en pantalla
    print(f"Escenario: {args.scenario} | entrenamientos: {len(runs)}")
    print(f"Normalización: SE [{bounds['se_min']:.3f}, {bounds['se_max']:.3f}] bps/Hz | "
          f"energía [{bounds['energy_min_J'] / 1000:.2f}, {bounds['energy_max_J'] / 1000:.2f}] kJ\n")
    print(f"{'agente':9s} {'n':>2s} {'hipervolumen':>17s} {'dist. utópico':>17s} "
          f"{'utilidad esperada':>19s} {'puntos frente':>14s}")
    for algo in ALGOS:
        hv, du = values(algo, "hypervolume"), values(algo, "utopia_distance")
        eu = values(algo, "expected_utility")
        fs = [r["front_size"] for r in per_run if r["algo"] == algo]
        if hv:
            print(f"{algo:9s} {len(hv):2d} {np.mean(hv):8.4f} ± {np.std(hv):6.4f} "
                  f"{np.mean(du):8.4f} ± {np.std(du):6.4f} "
                  f"{np.mean(eu):10.4f} ± {np.std(eu):6.4f} {np.mean(fs):9.1f}")
    if args.sensitivity:
        print()
        if not sens:
            print("Sensibilidad: no hay evaluation_w<N>.json de Envelope "
                  "(evaluate.py --algo envelope --weights N).")
        for r in sens:
            print(f"Envelope semilla {r['seed']}: {r['weights_base']} -> {r['weights']} preferencias | "
                  f"hipervolumen {r['hv_base']:.4f} -> {r['hv']:.4f} ({r['hv_change_pct']:+.1f} %) | "
                  f"utilidad esperada {r['eum_base']:.4f} -> {r['eum']:.4f} ({r['eum_change_pct']:+.1f} %) | "
                  f"puntos del frente {r['front_base']} -> {r['front']}")
    print()
    for row in dom_rows:
        print(f"{row['mono'].upper()} semilla {row['seed']}: dominado por Envelope "
              f"{row['dominated_by_envelope']}, por PGMORL {row['dominated_by_pgmorl']}, "
              f"por el frente MORL conjunto: {'sí' if row['dominated_by_union_morl'] else 'no'}")
    if args.baselines:
        print()
        if not baselines:
            print("Referencias: no hay results/<escenario>/baselines/*/evaluation_eval.json "
                  "(scripts/baselines.py).")
        else:
            print("Referencias (misma normalización que los agentes):")
            for r in base_rows:
                print(f"  {r['baseline']:14s} razón {r['ratio']:6.3f} | SE {r['se_mean']:.3f} | "
                      f"E {r['energy_kJ']:.2f} kJ | utilidad esperada {r['expected_utility']:.4f}")
            print(f"  Frente de referencias: hipervolumen {vs_rows[0]['hv_baselines_front']:.4f} | "
                  f"utilidad esperada {vs_rows[0]['eum_baselines_front']:.4f}")
            for algo in ALGOS:
                rr = [r for r in vs_rows if r["algo"] == algo]
                if rr:
                    sup = sum(r["hv_agent"] > r["hv_baselines_front"] for r in rr)
                    print(f"  {algo:9s} supera en hipervolumen al frente de referencias en "
                          f"{sup}/{len(rr)} semillas")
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

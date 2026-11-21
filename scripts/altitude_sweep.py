"""
¿Cuánto depende la eficiencia espectral (SE) de la posición del dron, según la altura de vuelo?

El dron recorre el área de servicio en zigzag a velocidad constante, a cada altura,
con los mismos receptores (misma semilla). Si la SE casi no cambia con la posición,
la posición no importa y no hay compromiso entre SE y energía; si cambia mucho,
la posición sí importa y la altura es adecuada para el estudio.

Uso, desde la raíz de sim-extension (unos 2-3 min por altura en el escritorio):
    python scripts/altitude_sweep.py --scenario simple_street_canyon --altitudes 60 100
    python scripts/altitude_sweep.py --scenario simple_street_canyon --altitudes 60 80 100

Cada altura se simula en un proceso aparte (un simulador por proceso).
Resultados en analysis/altitude_sweep_<escenario>.json y .png.
"""
import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

OUT = Path("analysis")


def lawnmower(area, margin, spacing):
    """Recorrido en zigzag: filas paralelas al eje x, separadas por `spacing` metros."""
    x0, x1, y0, y1 = area
    ys = np.arange(y0 + margin, y1 - margin + 1e-6, spacing)
    pts = []
    for i, y in enumerate(ys):
        xs = (x0 + margin, x1 - margin) if i % 2 == 0 else (x1 - margin, x0 + margin)
        pts += [(xs[0], y), (xs[1], y)]
    return np.array(pts, dtype=float)


def run_one(scenario, altitude, steps, speed, seed, spacing, margin, warmup):
    """Simula un recorrido a una altura y devuelve las mediciones por paso."""
    from sim_extension import adapter
    from sim_extension.envs import make_env          # carga el simulador antes que TensorFlow
    from sim_extension.scenarios import get_scenario

    sc = replace(get_scenario(scenario), altitude=float(altitude), max_steps=steps + warmup + 5)
    env = make_env(sc, reward="vector", action_mode="continuous")
    env.reset(seed=seed)
    u = env.unwrapped
    area = sc.area or adapter.get_scene_area(u)
    route = lawnmower(area, margin, spacing)
    k = 0
    rec = dict(xy=[], z=[], se=[], se_rx=[], speed=[])
    for t in range(warmup + steps):
        xy = np.asarray(adapter.get_uav_xy(u), float)
        if t < warmup:                                   # se estabiliza en el centro
            a = np.zeros(2)
        else:
            d = route[k] - xy
            if np.linalg.norm(d) < 5.0:                  # llegó al punto: siguiente
                k = (k + 1) % len(route)
                d = route[k] - xy
            n = np.linalg.norm(d)
            a = d / max(n, 1e-9) * min(speed, n) / sc.v_max
        _, _, term, trunc, info = env.step(a.astype(np.float32))
        if t >= warmup:
            rec["xy"].append(adapter.get_uav_xy(u))
            rec["z"].append(adapter.get_uav_z(u))
            rec["se"].append(info["SE"])
            rec["se_rx"].append(info["SE_per_rx"])
            rec["speed"].append(info["speed"])
        if term or trunc:
            break
    env.close()
    return {key: np.asarray(v, float).tolist() for key, v in rec.items()} | dict(
        altitude=float(altitude), area=list(map(float, area)), route=route.tolist())


def summarize(r):
    se = np.asarray(r["se"])
    se_rx = np.asarray(r["se_rx"])
    p10, p50, p90 = np.percentile(se, [10, 50, 90])
    return dict(
        altura_m=r["altitude"],
        pasos=len(se),
        altura_real_m=[round(float(np.min(r["z"])), 1), round(float(np.max(r["z"])), 1)],
        se_media=round(float(se.mean()), 3),
        se_p10=round(float(p10), 3), se_p50=round(float(p50), 3), se_p90=round(float(p90), 3),
        se_min=round(float(se.min()), 3), se_max=round(float(se.max()), 3),
        rango_p90_p10=round(float(p90 - p10), 3),
        variacion_relativa=round(float((p90 - p10) / max(p50, 1e-9)), 3),
        se_peor_receptor_media=round(float(se_rx.min(axis=1).mean()), 3),
    )


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lo = min(min(r["se"]) for r in results)
    hi = max(max(r["se"]) for r in results)
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 4.5), squeeze=False)
    for ax, r in zip(axes[0], results):
        xy = np.asarray(r["xy"])
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=r["se"], cmap="viridis", vmin=lo, vmax=hi, s=14)
        x0, x1, y0, y1 = r["area"]
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        s = summarize(r)
        ax.set_title(f"{r['altitude']:.0f} m: SE p10-p90 = {s['se_p10']:.2f}-{s['se_p90']:.2f} bps/Hz")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
    fig.colorbar(sc, ax=axes[0].tolist(), label="SE agregada [bps/Hz]")
    fig.savefig(path, dpi=130, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="simple_street_canyon")
    ap.add_argument("--altitudes", type=float, nargs="+", default=[60.0, 100.0])
    ap.add_argument("--steps", type=int, default=200, help="pasos del recorrido por altura")
    ap.add_argument("--speed", type=float, default=8.0, help="rapidez del recorrido [m/s]")
    ap.add_argument("--spacing", type=float, default=25.0, help="separación entre filas [m]")
    ap.add_argument("--margin", type=float, default=10.0, help="distancia al borde del área [m]")
    ap.add_argument("--warmup", type=int, default=10, help="pasos iniciales sin medir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)   # uso interno
    ap.add_argument("--tmp", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.one:                       # proceso hijo: una sola altura
        r = run_one(args.scenario, args.altitudes[0], args.steps, args.speed, args.seed,
                    args.spacing, args.margin, args.warmup)
        Path(args.tmp).write_text(json.dumps(r))
        return

    OUT.mkdir(exist_ok=True)
    results = []
    for h in args.altitudes:
        tmp = OUT / f".sweep_{args.scenario}_{h:g}.json"
        cmd = [sys.executable, __file__, "--one", "--tmp", str(tmp), "--scenario", args.scenario,
               "--altitudes", str(h), "--steps", str(args.steps), "--speed", str(args.speed),
               "--spacing", str(args.spacing), "--margin", str(args.margin),
               "--warmup", str(args.warmup), "--seed", str(args.seed)]
        print(f"== Altura {h:g} m ==", flush=True)
        p = subprocess.run(cmd, stderr=subprocess.PIPE, text=True)
        if p.returncode != 0:                      # muestra solo el final del error
            print("\n".join(p.stderr.strip().splitlines()[-25:]))
            sys.exit(f"Falló la simulación a {h:g} m")
        results.append(json.loads(tmp.read_text()))
        tmp.unlink()

    summary = [summarize(r) for r in results]
    print()
    print(f"{'altura':>7} {'SE media':>9} {'p10':>7} {'p90':>7} {'p90-p10':>8} {'var. rel.':>9} "
          f"{'peor rx':>8}")
    for s in summary:
        print(f"{s['altura_m']:>6.0f}m {s['se_media']:>9.3f} {s['se_p10']:>7.3f} {s['se_p90']:>7.3f} "
              f"{s['rango_p90_p10']:>8.3f} {s['variacion_relativa']:>9.1%} "
              f"{s['se_peor_receptor_media']:>8.3f}")
    print("\nvar. rel. = (p90 - p10) / mediana: cuánto cambia la SE al mover el dron.")
    print("peor rx = SE media del receptor peor atendido en cada paso.")

    stem = OUT / f"altitude_sweep_{args.scenario}"
    Path(f"{stem}.json").write_text(json.dumps(dict(
        scenario=args.scenario, seed=args.seed, speed=args.speed, summary=summary,
        runs=results), indent=1))
    try:
        plot(results, f"{stem}.png")
        print(f"\nFigura: {stem}.png")
    except ImportError:
        pass
    print(f"Datos: {stem}.json")


if __name__ == "__main__":
    main()

"""Verifica con el simulador REAL la movilidad con zona de seguridad (safe_zone.py).

Crea el entorno del escenario, reinicia con una semilla, deja el dron quieto
(acción nula) y registra dónde están los receptores en cada paso. Comprueba que el
simulador respetó las posiciones iniciales pedidas y dibuja las trayectorias.

Uso, desde la raíz de sim-extension (escritorio o clúster, con GPU):
    python scripts/check_safe_zone.py --steps 300 --seed 20000
Salida: figuras/safe_zone_seed<semilla>.png y un resumen en pantalla.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from sim_extension import adapter                        # carga el simulador antes que TensorFlow
from sim_extension.envs import make_env
from sim_extension.safe_zone import SafeZoneMobility
from sim_extension.scenarios import get_scenario


def find_wrapper(env, cls):
    while env is not None:
        if isinstance(env, cls):
            return env
        env = getattr(env, "env", None)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenario", default="simple_street_canyon")
    ap.add_argument("--seed", type=int, default=20000)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()

    sc = get_scenario(args.scenario)
    env = make_env(args.scenario, reward="vector", action_mode="continuous")
    sz = find_wrapper(env, SafeZoneMobility)
    if sz is None:
        raise SystemExit(f"El escenario {args.scenario} no usa la zona de seguridad "
                         f"(movilidad: {sc.mobility}).")
    _, info = env.reset(seed=args.seed)
    u = env.unwrapped
    asked = np.array(u._manual_rx_pos)[:, :2]
    got = adapter.get_receivers_xy(u)
    dev = float(np.max(np.linalg.norm(asked - got, axis=1)))
    print(f"Zona de seguridad: {np.round(info['safe_zone'], 1)} | rutas de "
          f"{min(info['route_length_m']):.0f} a {max(info['route_length_m']):.0f} m")
    print(f"Posiciones iniciales: desviación máxima respecto de las pedidas = {dev:.2f} m "
          f"-> {'OK' if dev < 1.0 else 'EL SIMULADOR NO RESPETÓ LAS POSICIONES PEDIDAS'}")

    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    track, inside, t0 = [got], [], time.time()
    for t in range(args.steps):
        _, _, term, trunc, info = env.step(zero)
        track.append(adapter.get_receivers_xy(u))
        inside.append(info["rx_in_zone"])
        if (t + 1) % 30 == 0:
            print(f"paso {t + 1:>3}: {inside[-1] * 100:5.1f} % de los receptores en la zona "
                  f"| {(time.time() - t0) / (t + 1):.2f} s por paso", flush=True)
        if term or trunc:
            print(f"El episodio terminó en el paso {t + 1} (terminated={term}).")
            break
    track = np.array(track)
    first = next((i + 1 for i, v in enumerate(inside) if v == 1.0), None)
    step_len = np.linalg.norm(np.diff(track, axis=0), axis=2)
    print(f"Todos en la zona desde el paso: {first}  | rapidez media al caminar: "
          f"{step_len[step_len > 0.05].mean() / sc.dt:.2f} m/s")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    fp = sz.fp
    fig, ax = plt.subplots(figsize=(8, 5.5))
    x0, x1, y0, y1 = fp.area
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.8, color="0.5"))
    for bx0, bx1, by0, by1 in fp.rects:
        ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, color="0.75"))
    c = np.array(info["safe_zone"])
    ax.add_patch(Circle(c, sz.radius, color="tab:green", alpha=0.25, label="zona de seguridad"))
    for i in range(track.shape[1]):
        ax.plot(track[:, i, 0], track[:, i, 1], lw=1.2)
        ax.plot(*track[0, i], "o", ms=4, color="k")
    ax.plot([], [], "o", ms=4, color="k", label="posición inicial")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"{args.scenario}, semilla {args.seed}: trayectorias de los receptores")
    ax.legend(loc="upper right", fontsize=8)
    out = Path("figuras") / f"safe_zone_seed{args.seed}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Figura: {out}")
    env.close()


if __name__ == "__main__":
    main()

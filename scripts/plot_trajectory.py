"""
Dibuja la trayectoria de un episodio de evaluación sobre el mapa de la escena.

  python scripts/plot_trajectory.py results_smoke/urban/envelope/seed0/trajectories_street_canyon/w_0.5_0.5_seed10000.npz
  python scripts/plot_trajectory.py <archivo.npz> --scene munich --zoom
  python scripts/plot_trajectory.py <archivo.npz> --no-scene

La escena se deduce de la carpeta (trajectories_<escenario>/ o results*/<escenario>/...)
y se dibuja como mapa de alturas (scripts/scene_heightmap.py; la primera vez se
calcula con Sionna y queda guardado).

Panel izquierdo: edificios en gris según su altura, trayectoria del dron coloreada
por rapidez (triángulo = inicio, cuadrado = fin) y receptores en rojo (círculo =
inicio). Panel derecho: SE agregada y rapidez por paso.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # scene_heightmap.py

BUILDING_MIN_M = 1.0      # alturas menores se dibujan como suelo


def infer_scenario(npz):
    p = Path(npz).resolve()
    if p.parent.name.startswith("trajectories_"):
        return p.parent.name[len("trajectories_"):]
    return p.parents[3].name              # results*/<escenario>/<agente>/seed<n>/trajectories/


def draw_scene(ax, name, res):
    from scene_heightmap import load_or_compute
    hm = load_or_compute(name, res)
    h = np.ma.masked_less(hm["height"], BUILDING_MIN_M)
    x, y, r = hm["x"], hm["y"], float(hm["res"])
    extent = (x[0] - r / 2, x[-1] + r / 2, y[0] - r / 2, y[-1] + r / 2)
    ax.set_facecolor("#f4f1ea")                                # suelo
    hmax = float(np.nanpercentile(hm["height"], 99.5)) or 1.0
    # gris claro (bajo) a gris medio (alto), para que la trayectoria se distinga
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("edif", ["#d9d9d9", "#5a5a5a"])
    im = ax.imshow(h, origin="lower", extent=extent, cmap=cmap, vmin=0, vmax=hmax,
                   interpolation="nearest", zorder=0)
    return im, extent


def area_of(name):
    try:
        from sim_extension.scenarios import SCENARIOS
        return SCENARIOS[name].area
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--scene", default=None, help="escenario o escena (por defecto, se deduce de la ruta)")
    ap.add_argument("--no-scene", action="store_true", help="no dibuja la escena")
    ap.add_argument("--zoom", action="store_true", help="encuadra el recorrido en vez de la escena completa")
    ap.add_argument("--res", type=float, default=1.0, help="resolución del mapa de alturas [m]")
    ap.add_argument("--out", default=None, help="archivo de salida (por defecto, junto al .npz)")
    args = ap.parse_args()
    d = np.load(args.npz)
    scene = args.scene or infer_scenario(args.npz)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw=dict(width_ratios=[1.3, 1]))

    extent = None
    if not args.no_scene:
        try:
            im, extent = draw_scene(ax, scene, args.res)
            fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.1,
                         label="altura del edificio [m]")
        except Exception as e:                       # sin Sionna o escena desconocida
            print(f"Aviso: no se pudo dibujar la escena '{scene}': {e}")
    area = area_of(scene)
    if area:
        x0, x1, y0, y1 = area
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--",
                                   lw=1, ec="tab:blue", label="área de servicio", zorder=1))

    rx = d["rx_xy"]                                     # [T+1, N, 2]
    for i in range(rx.shape[1]):
        ax.plot(rx[:, i, 0], rx[:, i, 1], color="tab:red", lw=0.9, alpha=0.7, zorder=2,
                label="receptores" if i == 0 else None)
        ax.plot(*rx[0, i], "o", color="tab:red", ms=3.5, zorder=2)
    xy, v = d["uav_xy"], d["speed"]
    ax.plot(xy[:, 0], xy[:, 1], color="k", lw=0.6, alpha=0.5, zorder=3)
    sc = ax.scatter(xy[1:, 0], xy[1:, 1], c=v, cmap="viridis", s=10, vmin=0,
                    vmax=max(10, float(v.max())), zorder=4)
    ax.plot(*xy[0], "^", color="k", mfc="w", ms=9, zorder=5, label="dron: inicio")
    ax.plot(*xy[-1], "s", color="k", mfc="w", ms=7, zorder=5, label="dron: fin")
    fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02, label="rapidez del dron [m/s]")

    if args.zoom or extent is None:
        pts = np.vstack([xy, rx.reshape(-1, 2)])
        lo, hi = pts.min(0), pts.max(0)
        m = max(20.0, 0.1 * float((hi - lo).max()))
        ax.set_xlim(lo[0] - m, hi[0] + m)
        ax.set_ylim(lo[1] - m, hi[1] + m)
    else:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Escena: {scene} | altura de vuelo {float(np.mean(d['uav_z'])):.0f} m")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    t = np.arange(1, len(v) + 1)
    ax2.plot(t, d["se"], color="tab:blue", label="SE agregada")
    ax2.set_xlabel("paso [s]")
    ax2.set_ylabel("SE agregada [bps/Hz]", color="tab:blue")
    ax3 = ax2.twinx()
    ax3.plot(t, v, color="tab:orange", lw=0.8)
    ax3.set_ylabel("rapidez [m/s]", color="tab:orange")
    E = (d["E_prop"] + d["E_comm"]).sum() / 1000
    ax2.set_title(f"SE media {d['se'].mean():.2f} bps/Hz | energía {E:.1f} kJ | {len(v)} pasos")

    out = Path(args.out) if args.out else Path(args.npz).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"Figura guardada en {out}")


if __name__ == "__main__":
    main()

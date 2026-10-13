"""
Mapa de alturas de una escena, visto desde arriba, para dibujar trayectorias.

Lanza rayos verticales en una grilla (igual que scene_survey.py) y guarda la
altura de lo que encuentra sobre el suelo. Se calcula una vez por escena y se
guarda en analysis/scenes/heightmap_<nombre>.npz; plot_trajectory.py lo reutiliza.

  python scripts/scene_heightmap.py simple_street_canyon          # nombre de escenario
  python scripts/scene_heightmap.py munich --res 2         # escena de Sionna, 2 m
  python scripts/scene_heightmap.py data/scenes/usach/scene.xml
"""
import argparse
import re
from pathlib import Path

import numpy as np

CACHE = Path("analysis/scenes")


def resolve_scene(name):
    """Nombre de escenario de sim-extension, escena incluida en Sionna o ruta a un XML."""
    try:
        from sim_extension.scenarios import SCENARIOS
        if name in SCENARIOS and SCENARIOS[name].scene_name:
            return SCENARIOS[name].scene_name
    except ImportError:
        pass
    return name


def cache_path(scene, res):
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(scene).stem if scene.endswith(".xml") else scene)
    return CACHE / f"heightmap_{tag}_{res:g}m.npz"


def compute(scene, res=1.0):
    import drjit as dr          # noqa: F401
    import mitsuba as mi
    import sionna.rt as rt

    s = rt.load_scene(getattr(rt.scene, scene, scene))
    bb = s.mi_scene.bbox()
    pmin = np.array([bb.min.x, bb.min.y, bb.min.z]).ravel().astype(float)
    pmax = np.array([bb.max.x, bb.max.y, bb.max.z]).ravel().astype(float)
    xs = np.arange(pmin[0], pmax[0] + res, res)
    ys = np.arange(pmin[1], pmax[1] + res, res)
    X, Y = np.meshgrid(xs, ys)
    z0 = pmax[2] + 10.0
    ray = mi.Ray3f(o=mi.Point3f(mi.Float(X.ravel().astype(np.float32)),
                                mi.Float(Y.ravel().astype(np.float32)),
                                mi.Float(np.full(X.size, z0, dtype=np.float32))),
                   d=mi.Vector3f(0.0, 0.0, -1.0))
    si = s.mi_scene.ray_intersect(ray)
    hit = np.array(si.is_valid()).astype(bool)
    z = np.where(hit, z0 - np.array(si.t), np.nan).reshape(X.shape)
    ground = float(np.nanpercentile(z, 5))
    return dict(x=xs, y=ys, height=(z - ground).astype(np.float32), ground=ground, res=res)


def load_or_compute(name, res=1.0):
    scene = resolve_scene(name)
    p = cache_path(scene, res)
    if p.exists():
        d = np.load(p)
        return {k: d[k] for k in d.files}
    hm = compute(scene, res)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **hm)
    print(f"Mapa de alturas guardado en {p}")
    return hm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--res", type=float, default=1.0, help="separación de la grilla [m]")
    args = ap.parse_args()
    hm = load_or_compute(args.scene, args.res)
    h = hm["height"]
    print(f"{h.shape[1]} x {h.shape[0]} celdas | x [{hm['x'][0]:.0f}, {hm['x'][-1]:.0f}] m | "
          f"y [{hm['y'][0]:.0f}, {hm['y'][-1]:.0f}] m | altura máx. {np.nanmax(h):.1f} m")


if __name__ == "__main__":
    main()

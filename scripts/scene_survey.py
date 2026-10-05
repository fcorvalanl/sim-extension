"""
Caracterización de escenas candidatas para los escenarios urbanos y suburbanos.
Guardar en sim-extension/scripts/ y ejecutar una escena a la vez:

    python scripts/scene_survey.py munich
    python scripts/scene_survey.py florence
    python scripts/scene_survey.py ruta/a/mi_escena.xml        # escena propia
    python scripts/scene_survey.py florence --sim              # + prueba en el simulador

Para comparar escenas sobre la MISMA área (por ejemplo, las dos de la USACH):
    python scripts/scene_survey.py data/scenes/usach/scene.xml --area data/scenes/usach --nombre usach_propia
    python scripts/scene_survey.py ../Environment-drones/Mapas-Sionna/xx-aaa.xml \
        --area data/scenes/usach_autores --nombre usach_autores
--area lee el centro del área de servicio de <carpeta>/metadata.json; sin ella,
se usa el centro de la escena.

1. Geometría (solo Sionna, rápido): lanza rayos verticales en una grilla cada
   ESPACIADO metros y mide, en toda la escena y en un cuadrado central de
   LADO x LADO metros (el área común candidata):
     - tamaño de la escena,
     - fracción del área ocupada por edificios (altura > UMBRAL sobre el suelo),
     - altura de los edificios: media, mediana, percentil 90 y máxima,
     - fracción de puntos con edificios sobre la altura de vuelo.
2. Con --sim: crea el DroneEnv con esa escena, en el centro del área, da 10
   pasos en vuelo estacionario y mide el tiempo por paso y dónde aparecen los
   receptores.
El resultado se guarda en analysis/scenes/<escena>.json.
"""
import json
import sys
import time
from pathlib import Path

if "--sim" in sys.argv:                       # el simulador antes que TensorFlow
    from env.environment.gymnasium_env import DroneEnv

import numpy as np

ESPACIADO = 5.0       # m entre rayos
UMBRAL = 3.0          # m sobre el suelo para considerar un punto como edificio
LADO = 1000.0         # m del cuadrado central (área común candidata)
ALTURA_VUELO = 100.0  # m


def estadisticas(h_edificio, total):
    if h_edificio.size == 0:
        return dict(fraccion_construida=0.0)
    return dict(
        fraccion_construida=round(h_edificio.size / total, 3),
        altura_media_m=round(float(h_edificio.mean()), 1),
        altura_mediana_m=round(float(np.median(h_edificio)), 1),
        altura_p90_m=round(float(np.percentile(h_edificio, 90)), 1),
        altura_max_m=round(float(h_edificio.max()), 1),
        fraccion_sobre_vuelo=round(float(np.mean(h_edificio > ALTURA_VUELO)), 4),
    )


def geometria(nombre, centro_area=None):
    import drjit as dr          # noqa: F401
    import mitsuba as mi
    import sionna.rt as rt

    ruta = getattr(rt.scene, nombre, nombre)   # escena incluida o archivo XML
    scene = rt.load_scene(ruta)
    bbox = scene.mi_scene.bbox()
    pmin = np.array([bbox.min.x, bbox.min.y, bbox.min.z]).ravel().astype(float)
    pmax = np.array([bbox.max.x, bbox.max.y, bbox.max.z]).ravel().astype(float)

    xs = np.arange(pmin[0], pmax[0], ESPACIADO)
    ys = np.arange(pmin[1], pmax[1], ESPACIADO)
    X, Y = np.meshgrid(xs, ys)
    X, Y = X.ravel(), Y.ravel()
    z0 = pmax[2] + 10.0
    ray = mi.Ray3f(o=mi.Point3f(mi.Float(X.astype(np.float32)), mi.Float(Y.astype(np.float32)),
                                mi.Float(np.full(X.size, z0, dtype=np.float32))),
                   d=mi.Vector3f(0.0, 0.0, -1.0))
    si = scene.mi_scene.ray_intersect(ray)
    hit = np.array(si.is_valid()).astype(bool)
    z = np.where(hit, z0 - np.array(si.t), np.nan)

    suelo = float(np.nanpercentile(z, 5))       # nivel del suelo aproximado
    h = z - suelo
    centro = np.asarray(centro_area, float) if centro_area is not None else (pmin[:2] + pmax[:2]) / 2
    en_cuadrado = (np.abs(X - centro[0]) <= LADO / 2) & (np.abs(Y - centro[1]) <= LADO / 2)

    def resumen(mascara):
        validos = mascara & hit
        h_ed = h[validos & (h > UMBRAL)]
        return estadisticas(h_ed, max(int(validos.sum()), 1))

    tam = pmax[:2] - pmin[:2]
    return dict(
        escena=nombre,
        tamano_m=[round(float(tam[0])), round(float(tam[1]))],
        centro_xy=[round(float(centro[0]), 1), round(float(centro[1]), 1)],
        cabe_cuadrado_de_lado=bool(np.all(centro - LADO / 2 >= pmin[:2]) and
                                   np.all(centro + LADO / 2 <= pmax[:2])),
        nivel_suelo_m=round(suelo, 1),
        rayos_sin_impacto=round(float(1 - hit.mean()), 3),
        escena_completa=resumen(np.ones_like(hit)),
        cuadrado_central=resumen(en_cuadrado),
    ), centro


def prueba_simulador(nombre, centro):
    env = DroneEnv(scene_name=nombre, mode_set_vuelo=6, step_durations=1.0, run_metrics=True,
                   drone_start=(float(centro[0]), float(centro[1]), ALTURA_VUELO))
    env.reset(seed=10_000)
    u = env.unwrapped
    rx = np.array([[r.x, r.y] for r in u.receptores])
    tiempos, terminado = [], False
    for _ in range(10):
        t0 = time.perf_counter()
        _, _, terminated, _, info = env.step(np.zeros(4, dtype=np.float32))
        tiempos.append(time.perf_counter() - t0)
        terminado = terminado or terminated
    sinr = [m["sinr_eff_db"] for m in info.get("ue_metrics", [])]
    env.close()
    return dict(
        ms_por_paso=round(float(np.mean(tiempos[3:])) * 1000),   # sin los primeros (compilación)
        termino_por_colision=bool(terminado),
        receptores=len(rx),
        receptores_x=[round(float(rx[:, 0].min())), round(float(rx[:, 0].max()))],
        receptores_y=[round(float(rx[:, 1].min())), round(float(rx[:, 1].max()))],
        sinr_db_media=round(float(np.mean(sinr)), 1) if sinr else None,
    )


if __name__ == "__main__":
    argv = sys.argv[1:]

    def opcion(flag):
        if flag in argv:
            i = argv.index(flag)
            valor = argv[i + 1]
            del argv[i:i + 2]
            return valor
        return None

    area_dir, etiqueta = opcion("--area"), opcion("--nombre")
    args = [a for a in argv if not a.startswith("--")]
    if not args:
        sys.exit("Uso: python scripts/scene_survey.py <escena o archivo.xml> [--sim] "
                 "[--area carpeta] [--nombre etiqueta]")
    nombre = args[0]
    centro_area = None
    if area_dir:
        meta = json.loads((Path(area_dir) / "metadata.json").read_text())
        centro_area = meta["service_center_local"]
    resultado, centro = geometria(nombre, centro_area)
    if "--sim" in sys.argv:
        resultado["simulador"] = prueba_simulador(nombre, centro)
    texto = json.dumps(resultado, indent=2, ensure_ascii=False)
    salida = Path("analysis/scenes") / f"{etiqueta or Path(nombre).stem}.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(texto)
    print(texto)
    print(f"Guardado en {salida}")

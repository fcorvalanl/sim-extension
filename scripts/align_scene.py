"""
Alinea una escena hecha con Blender/Blosm (por ejemplo, la de Santiago de
Environment-drones) con los datos de OpenStreetMap, para conocer su origen.

Blosm proyecta los datos con una proyección transversal de Mercator centrada en
un punto (lat0, lon0) que se elige al importar, y ese punto queda en (0, 0). Si
no está documentado, se estima así: los edificios con nombre aparecen tanto en
la escena (nombre del archivo de malla) como en OpenStreetMap; se busca el
origen que hace coincidir sus posiciones. Si la coincidencia es buena para
todos (residuos de pocos metros), la alineación es confiable.

Uso (en el entorno de escenas, después de build_scene.py, que descarga los datos):
    python scripts/align_scene.py ../Environment-drones/Mapas-Sionna/xx-aaa.xml \
        data/scenes/usach/raw/buildings_osm.geojson
"""
import argparse
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def clave(nombre):
    """Normaliza un nombre como lo hace Blosm: sin tildes, no alfanuméricos -> '_'."""
    s = re.sub(r"[^0-9A-Za-z]", "_", str(nombre))
    return re.sub(r"_+", "_", s).strip("_").lower()


def clave_sin_tildes(nombre):
    s = unicodedata.normalize("NFKD", str(nombre)).encode("ascii", "ignore").decode()
    return clave(s)


def mallas_por_edificio(xml_path):
    """{nombre normalizado: centroide xy} a partir de las mallas del XML."""
    import trimesh
    xml_path = Path(xml_path)
    grupos = {}
    for shape in ET.parse(xml_path).getroot().iter("shape"):
        f = shape.find("string[@name='filename']")
        if f is None:
            continue
        rel = f.get("value")
        nombre = Path(rel).stem.split("-itu_")[0]
        if re.fullmatch(r"(element|building|mesh|object)_?\d*", nombre, flags=re.I):
            continue                                   # mallas sin nombre real
        m = trimesh.load(xml_path.parent / rel, process=False)
        grupos.setdefault(clave(nombre), []).append(np.asarray(m.vertices))
    return {k: np.vstack(v) for k, v in grupos.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("osm_geojson")
    ap.add_argument("--lat0", type=float, default=-33.449694, help="estimación inicial")
    ap.add_argument("--lon0", type=float, default=-70.683306)
    args = ap.parse_args()

    import geopandas as gpd
    from pyproj import Transformer

    verts = mallas_por_edificio(args.xml)
    rangos = np.ptp(np.vstack(list(verts.values())), axis=0) if verts else None
    print(f"Mallas con nombre: {len(verts)} | extensión de sus vértices (x, y, z): "
          f"{np.round(rangos, 1) if rangos is not None else '-'}")

    osm = gpd.read_file(args.osm_geojson)
    osm = osm[osm["name"].notna()] if "name" in osm.columns else osm.iloc[0:0]
    lat0, lon0 = args.lat0, args.lon0

    def proyectar(lat0, lon0):
        crs = f"+proj=tmerc +lat_0={lat0} +lon_0={lon0} +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m"
        return osm.to_crs(crs)

    pares = []
    for _ in range(4):                                  # refinamiento del origen
        p = proyectar(lat0, lon0)
        pares = []
        for nombre, geom in zip(p["name"], p.geometry):
            for k in (clave(nombre), clave_sin_tildes(nombre)):
                if k in verts:
                    c_osm = np.array([geom.centroid.x, geom.centroid.y])
                    c_esc = verts[k][:, :2].mean(axis=0)
                    pares.append((nombre, c_osm, c_esc))
                    break
        if not pares:
            raise SystemExit("No hay edificios con nombre en común: revisar los nombres o el área.")
        d = np.median([c_esc - c_osm for _, c_osm, c_esc in pares], axis=0)
        # El origen de la escena está en (-d) del sistema actual: se mueve el centro allí
        inv = Transformer.from_crs(
            f"+proj=tmerc +lat_0={lat0} +lon_0={lon0} +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m",
            4326, always_xy=True)
        lon0, lat0 = inv.transform(-d[0], -d[1])

    p = proyectar(lat0, lon0)
    res = []
    for nombre, c_osm, c_esc in pares:
        geom = p.loc[p["name"] == nombre].geometry.iloc[0]
        c_osm = np.array([geom.centroid.x, geom.centroid.y])
        res.append(dict(edificio=nombre, residuo_m=round(float(np.linalg.norm(c_esc - c_osm)), 2)))
    r = np.array([x["residuo_m"] for x in res])
    out = dict(origen_lat=round(lat0, 7), origen_lon=round(lon0, 7), edificios_comparados=len(res),
               residuo_mediana_m=round(float(np.median(r)), 2), residuo_max_m=round(float(r.max()), 2),
               detalle=sorted(res, key=lambda x: -x["residuo_m"]))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    Path("analysis/scenes").mkdir(parents=True, exist_ok=True)
    Path("analysis/scenes/alineacion.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("Guardado en analysis/scenes/alineacion.json")


if __name__ == "__main__":
    main()

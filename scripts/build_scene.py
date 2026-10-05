"""
Construye una escena de Sionna RT (XML de Mitsuba + mallas PLY) a partir de
OpenStreetMap, de forma reproducible.

Uso (en un entorno virtual SEPARADO del de entrenamiento, ver README de escenas):
    python scripts/build_scene.py data/scenes/usach/config.json

Pasos:
  1. Descarga los edificios de OpenStreetMap que cubren la extensión de la
     escena (`scene_bbox_local`, o el área de servicio más `margin_m`). Guarda
     los datos originales y la fecha de descarga.
  2. Proyecta (UTM 19S, o transversal de Mercator con `"projection": "tmerc"`)
     y deja el origen de la escena en (0, 0).
  3. Asigna una altura a cada edificio, en este orden de prioridad:
       a. corrección manual (archivo `height_overrides`, con su fuente),
       b. etiqueta `height` de OpenStreetMap,
       c. niveles (`building:levels`) x `level_height_m`,
       d. valor por defecto según el tipo de edificio.
     Registra el origen de cada altura.
  4. Extruye los polígonos, agrupa las mallas por material y escribe el XML con
     los materiales de radio de Sionna (mismo formato que la escena de Múnich).
  5. Descarga la red peatonal (calles y senderos) y la guarda en coordenadas
     locales: walk_network.json, usada por las rutas de los receptores.
  6. Si config.json indica `safe_zones_geojson` (polígonos en latitud/longitud,
     por ejemplo dibujados en geojson.io), los convierte a coordenadas locales:
     safe_zones_local.json, usado por el escenario de evacuación.
Salidas en `output_dir`: scene.xml, meshes/, raw/, buildings_local.geojson,
walk_network.json, safe_zones_local.json y metadata.json.

Solo actualizar las zonas de seguridad (sin volver a descargar ni construir):
    python scripts/build_scene.py data/scenes/usach/config.json --zones-only

Escena hecha por otros (por ejemplo, la de Environment-drones, hecha con Blosm):
    python scripts/build_scene.py data/scenes/usach_autores/config.json --network-only
genera solo la red peatonal y las zonas, en las coordenadas de esa escena. Para
eso, config.json indica "projection": "tmerc" y el origen de la escena
(origin_lat, origin_lon), estimado con scripts/align_scene.py.

Coordenadas: el punto (0, 0) es el origen de la escena (origin_lat/lon; si no
se indica, el centro del área). El área de servicio es un cuadrado de lado
side_m centrado en (center_lat, center_lon), que puede no coincidir con el origen.
"""
import argparse
import datetime
import json
import re
from pathlib import Path

import numpy as np

EPSG_UTM = 32719      # UTM zona 19 Sur (Santiago)


def parse_number(value):
    """'12', '12.5 m', '12,5' -> float; cualquier otra cosa -> None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    m = re.search(r"\d+(?:[.,]\d+)?", str(value))
    return float(m.group().replace(",", ".")) if m else None


def building_height(row, cfg, overrides=None):
    key = f"{row.get('element', 'way')}/{row.get('id')}"
    if overrides and key in overrides:
        o = overrides[key]
        if "height_m" in o:
            return float(o["height_m"]), "manual"
        return float(o["levels"]) * cfg["level_height_m"], "manual"
    h = parse_number(row.get("height"))
    if h and h > 0:
        return h, "height"
    lv = parse_number(row.get("building:levels"))
    if lv and lv > 0:
        return lv * cfg["level_height_m"], "levels"
    btype = str(row.get("building", "yes"))
    return cfg["default_height_by_type"].get(btype, cfg["default_height_m"]), "default"


def material_for(height, cfg):
    return cfg["material_tall"] if height >= cfg["tall_threshold_m"] else cfg["material_low"]


def write_xml(path, materials, shapes, thickness):
    lines = ['<scene version="2.1.0">', "", "<!-- Materials -->", ""]
    for mat in sorted(materials):
        lines += [f'\t<bsdf type="itu-radio-material" id="{mat}">',
                  f'\t\t<string name="type" value="{mat}"/>',
                  f'\t\t<float name="thickness" value="{thickness}"/>',
                  "\t</bsdf>", ""]
    lines += ["<!-- Shapes -->", ""]
    for shape_id, filename, mat in shapes:
        lines += [f'\t<shape type="ply" id="{shape_id}">',
                  f'\t\t<string name="filename" value="{filename}"/>',
                  '\t\t<boolean name="face_normals" value="true"/>',
                  f'\t\t<ref id="{mat}" name="bsdf"/>',
                  "\t</shape>"]
    lines += ["", "</scene>", ""]
    Path(path).write_text("\n".join(lines))


def scene_crs(cfg):
    """Proyección de la escena: UTM 19S (escenas propias) o transversal de Mercator
    centrada en el origen (escenas hechas con Blosm)."""
    if cfg.get("projection", "utm") == "tmerc":
        return (f"+proj=tmerc +lat_0={cfg['origin_lat']} +lon_0={cfg['origin_lon']} "
                "+k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m")
    return f"EPSG:{EPSG_UTM}"


def to_local(cfg):
    """Función (lon, lat) -> (x, y) locales de la escena."""
    from pyproj import Transformer
    t = Transformer.from_crs(4326, scene_crs(cfg), always_xy=True)
    lat0 = cfg.get("origin_lat", cfg["center_lat"])
    lon0 = cfg.get("origin_lon", cfg["center_lon"])
    ox_, oy_ = t.transform(lon0, lat0)

    def f(lon, lat):
        x, y = t.transform(lon, lat)
        return x - ox_, y - oy_
    return f


def service_area(cfg):
    """Centro y límites del área de servicio en coordenadas locales."""
    cx, cy = to_local(cfg)(cfg["center_lon"], cfg["center_lat"])
    h = cfg["side_m"] / 2
    return (cx, cy), (cx - h, cx + h, cy - h, cy + h)


def convert_safe_zones(cfg, out):
    """GeoJSON de zonas (lat/lon) -> safe_zones_local.json (polígonos locales)."""
    src = cfg.get("safe_zones_geojson")
    if not src:
        print("Sin zonas de seguridad (safe_zones_geojson no definido en config.json)")
        return None
    if not Path(src).exists():
        print(f"Aviso: no existe {src}; se omiten las zonas de seguridad. "
              "Cuando lo crees, conviértelo con --zones-only.")
        return None
    f = to_local(cfg)
    data = json.loads(Path(src).read_text())
    zones = []
    for k, feat in enumerate(data["features"]):
        geom = feat["geometry"]
        rings = ([geom["coordinates"][0]] if geom["type"] == "Polygon"
                 else [p[0] for p in geom["coordinates"]])
        name = (feat.get("properties") or {}).get("name", f"zona_{k}")
        for j, ring in enumerate(rings):
            poly = [[round(v, 2) for v in f(lon, lat)] for lon, lat in ring]
            zones.append(dict(name=name if len(rings) == 1 else f"{name}_{j}", polygon=poly))
    (out / "safe_zones_local.json").write_text(json.dumps(zones, indent=1, ensure_ascii=False))
    print(f"Zonas de seguridad: {len(zones)} -> {out / 'safe_zones_local.json'}")
    return len(zones)


def export_walk_network(cfg, out):
    """Red peatonal de OpenStreetMap -> walk_network.json (nodos y aristas locales).
    Solo dentro del área de servicio: los receptores nunca salen de ella."""
    import osmnx as ox
    (cx, cy), (x0, x1, y0, y1) = service_area(cfg)
    G = ox.graph_from_point((cfg["center_lat"], cfg["center_lon"]), dist=cfg["side_m"] / 2 + 50,
                            network_type="walk", simplify=True)
    f = to_local(cfg)
    nodes = {}
    for n, d in G.nodes(data=True):
        x, y = f(d["x"], d["y"])
        if x0 <= x <= x1 and y0 <= y <= y1:
            nodes[str(n)] = [round(x, 2), round(y, 2)]
    edges = [[str(u), str(v), round(float(d.get("length", 0.0)), 2)]
             for u, v, d in G.edges(data=True) if str(u) in nodes and str(v) in nodes]
    (out / "walk_network.json").write_text(json.dumps(dict(nodes=nodes, edges=edges)))
    print(f"Red peatonal: {len(nodes)} nodos, {len(edges)} aristas -> {out / 'walk_network.json'}")
    return len(nodes), len(edges)


def scene_bbox(cfg):
    """Extensión de la escena en coordenadas locales: (x_min, x_max, y_min, y_max).
    Por defecto, el área de servicio más un margen; con `scene_bbox_local`, la
    extensión indicada (por ejemplo, la misma de otra escena, para compararlas)."""
    if cfg.get("scene_bbox_local"):
        return tuple(float(v) for v in cfg["scene_bbox_local"])
    _, (x0, x1, y0, y1) = service_area(cfg)
    m = cfg["margin_m"]
    return x0 - m, x1 + m, y0 - m, y1 + m


def area_metadata(cfg):
    (cx, cy), area = service_area(cfg)
    return dict(service_center_local=[round(cx, 2), round(cy, 2)],
                service_area_local=[round(v, 2) for v in area],
                projection=cfg.get("projection", "utm"),
                origin_lat=cfg.get("origin_lat", cfg["center_lat"]),
                origin_lon=cfg.get("origin_lon", cfg["center_lon"]))


def network_only(cfg):
    """Para escenas hechas por otros: solo red peatonal, zonas y metadatos."""
    import osmnx as ox
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    n_nodes, n_edges = export_walk_network(cfg, out)
    n_zones = convert_safe_zones(cfg, out)
    meta = dict(name=cfg["name"], scene_xml=cfg.get("scene_xml"),
                center_lat=cfg["center_lat"], center_lon=cfg["center_lon"], side_m=cfg["side_m"],
                **area_metadata(cfg),
                osm_download_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                osmnx_version=ox.__version__, walk_network=dict(nodes=n_nodes, edges=n_edges),
                safe_zones=n_zones, origin_source=cfg.get("origin_source"),
                attribution="Datos © colaboradores de OpenStreetMap, licencia ODbL")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--zones-only", action="store_true",
                    help="solo convierte las zonas de seguridad")
    ap.add_argument("--network-only", action="store_true",
                    help="escena hecha por otros: solo red peatonal, zonas y metadatos")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.zones_only:
        convert_safe_zones(cfg, Path(cfg["output_dir"]))
        return
    if args.network_only:
        network_only(cfg)
        return

    import geopandas as gpd
    import osmnx as ox
    import trimesh
    from pyproj import Transformer
    from shapely.geometry import MultiPolygon, Polygon, box

    out = Path(cfg["output_dir"])
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    bx0, bx1, by0, by1 = scene_bbox(cfg)

    # 1. Descarga: un cuadrado centrado en el origen que cubre toda la escena
    lat0 = cfg.get("origin_lat", cfg["center_lat"])
    lon0 = cfg.get("origin_lon", cfg["center_lon"])
    radio = max(abs(bx0), abs(bx1), abs(by0), abs(by1)) + 20
    gdf = ox.features_from_point((lat0, lon0), tags={"building": True}, dist=radio)
    gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].reset_index()
    raw = gdf.copy()
    for col in raw.columns:
        if col != "geometry" and raw[col].map(lambda v: isinstance(v, (list, dict))).any():
            raw[col] = raw[col].astype(str)
    raw.to_file(out / "raw" / "buildings_osm.geojson", driver="GeoJSON")
    descarga = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

    # 2. Proyección de la escena y origen en (0, 0); recorte a la extensión de la escena
    proj = gdf.to_crs(scene_crs(cfg))
    ox_, oy_ = Transformer.from_crs(4326, scene_crs(cfg), always_xy=True).transform(lon0, lat0)
    proj["geometry"] = proj.geometry.translate(-ox_, -oy_).buffer(0).intersection(
        box(bx0, by0, bx1, by1))
    proj = proj[~proj.geometry.is_empty & (proj.geometry.area >= cfg["min_area_m2"])].copy()

    # 3. Alturas
    overrides = {}
    if cfg.get("height_overrides") and Path(cfg["height_overrides"]).exists():
        overrides = json.loads(Path(cfg["height_overrides"]).read_text()).get("buildings", {})
        print(f"Correcciones manuales de altura: {len(overrides)}")
    hs = proj.apply(lambda r: building_height(r, cfg, overrides), axis=1)
    proj["height_m"] = [h for h, _ in hs]
    proj["height_source"] = [s for _, s in hs]
    proj["material"] = [material_for(h, cfg) for h in proj["height_m"]]

    # 4. Mallas por material (base 5 cm bajo el suelo, para evitar caras coplanares)
    meshes = {}
    for geom, h, mat in zip(proj.geometry, proj["height_m"], proj["material"]):
        polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
        for poly in polys:
            if isinstance(poly, Polygon) and poly.area >= cfg["min_area_m2"]:
                m = trimesh.creation.extrude_polygon(poly, height=h + 0.05)
                m.apply_translation([0, 0, -0.05])
                meshes.setdefault(mat, []).append(m)
    shapes = []
    for mat, parts in meshes.items():
        fname = f"meshes/buildings-{mat}.ply"
        trimesh.util.concatenate(parts).export(out / fname)
        shapes.append((f"mesh-buildings-{mat}", fname, mat))
    ground = trimesh.Trimesh(vertices=[[bx0, by0, 0], [bx1, by0, 0], [bx1, by1, 0], [bx0, by1, 0]],
                             faces=[[0, 1, 2], [0, 2, 3]])
    ground.export(out / "meshes" / "ground.ply")
    shapes.append(("mesh-ground", "meshes/ground.ply", cfg["material_ground"]))
    write_xml(out / "scene.xml", set(meshes) | {cfg["material_ground"]}, shapes,
              cfg["material_thickness_m"])

    # Salidas para la evacuación y para la tesis
    proj["osm_key"] = proj["element"].astype(str) + "/" + proj["id"].astype(str)
    proj[["osm_key", "height_m", "height_source", "material", "building", "geometry"]].to_file(
        out / "buildings_local.geojson", driver="GeoJSON")
    n_nodes, n_edges = export_walk_network(cfg, out)
    n_zones = convert_safe_zones(cfg, out)
    fuentes = proj["height_source"].value_counts(normalize=True).round(3).to_dict()
    meta = dict(
        name=cfg["name"], center_lat=cfg["center_lat"], center_lon=cfg["center_lon"],
        side_m=cfg["side_m"], scene_bbox_local=[round(v, 2) for v in (bx0, bx1, by0, by1)],
        crs=scene_crs(cfg), origin_source=cfg.get("origin_source"),
        osm_download_utc=descarga, osmnx_version=ox.__version__,
        buildings=int(len(proj)), height_sources=fuentes,
        height_max_m=float(proj["height_m"].max()),
        height_rules=dict(level_height_m=cfg["level_height_m"],
                          default_height_m=cfg["default_height_m"],
                          default_height_by_type=cfg["default_height_by_type"]),
        walk_network=dict(nodes=n_nodes, edges=n_edges), safe_zones=n_zones,
        **area_metadata(cfg),
        attribution="Datos © colaboradores de OpenStreetMap, licencia ODbL")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    altos = proj[proj["height_m"] >= cfg.get("review_height_m", 20)].sort_values("height_m", ascending=False)
    lista = [dict(osm_key=k, height_m=round(float(h), 1), source=s_, building=str(b))
             for k, h, s_, b in zip(altos["osm_key"], altos["height_m"], altos["height_source"], altos["building"])]
    (out / "tall_buildings.json").write_text(json.dumps(lista, indent=1, ensure_ascii=False))
    print(f"Edificios de {cfg.get('review_height_m', 20)} m o más: {len(lista)} (ver tall_buildings.json)")
    print(f"\nEscena escrita en {out / 'scene.xml'}")


if __name__ == "__main__":
    main()

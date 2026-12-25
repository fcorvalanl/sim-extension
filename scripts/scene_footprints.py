"""Huellas (planta) de los edificios de una escena de Sionna RT, para la movilidad
con zona de seguridad (sim_extension/safe_zone.py).

Lee el XML de la escena y sus mallas PLY sin cargar Sionna ni Mitsuba (solo numpy),
y guarda data/scenes/<escena>/footprints.json:
  area:      (x_min, x_max, y_min, y_max) del suelo [m]
  buildings: lista de {name, rect: [x_min, x_max, y_min, y_max], height}

Uso, desde la raíz de sim-extension:
    python scripts/scene_footprints.py simple_street_canyon
    python scripts/scene_footprints.py ruta/a/escena.xml --name mi_escena

Solo admite edificios con planta rectangular alineada con los ejes (como los de
simple_street_canyon); si no lo es, se detiene y lo avisa.
"""
import argparse
import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CODES = {"float": "f", "float32": "f", "double": "d", "float64": "d", "uchar": "B", "uint8": "B",
         "char": "b", "int8": "b", "short": "h", "int16": "h", "ushort": "H", "uint16": "H",
         "int": "i", "int32": "i", "uint": "I", "uint32": "I"}


def ply_vertices(path):
    """Vértices (N, 3) de un PLY binario little-endian o ASCII."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header") + len(b"end_header")
    end = raw.index(b"\n", end) + 1
    header = raw[:end].decode("ascii").splitlines()
    fmt = next(l for l in header if l.startswith("format")).split()[1]
    n = int(next(l for l in header if l.startswith("element vertex")).split()[-1])
    props, element = [], None
    for line in header:
        if line.startswith("element"):
            element = line.split()[1]
        elif line.startswith("property") and element == "vertex":
            props.append(line.split())
    names = [p[-1] for p in props]
    ix = [names.index(c) for c in ("x", "y", "z")]
    if fmt == "ascii":
        rows = raw[end:].decode("ascii").split("\n")[:n]
        v = np.array([[float(t) for t in r.split()] for r in rows])
    elif fmt == "binary_little_endian":
        if any(p[1] == "list" for p in props):
            raise ValueError(f"{path}: propiedad de lista en los vértices")
        rec = "<" + "".join(CODES[p[1]] for p in props)
        size = struct.calcsize(rec)
        v = np.array([struct.unpack_from(rec, raw, end + i * size) for i in range(n)])
    else:
        raise ValueError(f"{path}: formato {fmt} no admitido")
    return v[:, ix]


def scene_path(name):
    """XML de una escena incluida en Sionna RT (sin importar Sionna) o una ruta."""
    p = Path(name)
    if p.suffix == ".xml":
        return p
    import importlib.util
    spec = importlib.util.find_spec("sionna.rt")
    if spec is None:
        raise SystemExit("No se encontró sionna.rt: active el entorno virtual del proyecto.")
    root = Path(spec.origin).parent / "scenes" / name
    return root / f"{name}.xml"


def footprints(xml_path, tol=0.05):
    xml_path = Path(xml_path)
    area, buildings = None, []
    for shape in ET.parse(xml_path).getroot().iter("shape"):
        fn = next((s.get("value") for s in shape.iter("string") if s.get("name") == "filename"), None)
        if fn is None:
            continue
        v = ply_vertices(xml_path.parent / fn)
        name = shape.get("id", fn).replace("mesh-", "")
        x0, y0, z0 = v.min(axis=0)
        x1, y1, z1 = v.max(axis=0)
        if z1 - z0 < 0.5:                     # plano: el suelo
            area = [float(x0), float(x1), float(y0), float(y1)]
            continue
        # planta rectangular alineada: cada vértice está en una esquina de la caja
        on_x = np.minimum(abs(v[:, 0] - x0), abs(v[:, 0] - x1)) < tol
        on_y = np.minimum(abs(v[:, 1] - y0), abs(v[:, 1] - y1)) < tol
        if not (on_x.all() and on_y.all()):
            raise SystemExit(f"{name}: su planta no es un rectángulo alineado con los ejes.")
        buildings.append(dict(name=name, rect=[round(float(x0), 3), round(float(x1), 3),
                                              round(float(y0), 3), round(float(y1), 3)],
                              height=round(float(z1), 2)))
    if area is None:
        raise SystemExit("La escena no tiene suelo: no se puede fijar el área.")
    return dict(source=str(xml_path.name), area=[round(a, 3) for a in area],
                buildings=sorted(buildings, key=lambda b: b["name"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene", help="escena de Sionna (p. ej. simple_street_canyon) o ruta a un XML")
    ap.add_argument("--name", help="carpeta de salida en data/scenes/ (por defecto, el nombre de la escena)")
    args = ap.parse_args()
    xml = scene_path(args.scene)
    data = footprints(xml)
    out = REPO / "data" / "scenes" / (args.name or Path(args.scene).stem) / "footprints.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2))
    print(f"{len(data['buildings'])} edificios, área {data['area']} -> {out}")


if __name__ == "__main__":
    main()

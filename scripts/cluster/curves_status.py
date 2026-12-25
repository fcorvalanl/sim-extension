"""Avance de las curvas: último punto medido de cada corrida.

Uso, desde la raíz de sim-extension:  python scripts/cluster/curves_status.py
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "curves")
files = sorted(root.glob("*/*_seed*.json"))
if not files:
    sys.exit(f"Sin curvas en {root}/")
for f in files:
    d = json.loads(f.read_text())
    c = d["curve"]
    if not c:
        print(f"{f.parent.name}/{f.stem}: sin validaciones aún")
        continue
    last, best = c[-1], max(c, key=lambda p: p["value"])
    h = last["elapsed_s"] / 3600
    rate = last["steps"] / last["elapsed_s"] if last["elapsed_s"] else 0
    left = (d["steps"] - last["steps"]) / rate / 3600 if rate and not d["finished"] else 0
    estado = "TERMINADA" if d["finished"] else f"faltan ~{left:.0f} h"
    print(f"{f.parent.name}/{f.stem}: {last['steps']:>7}/{d['steps']} pasos, "
          f"último {last['value']:.4f}, mejor {best['value']:.4f} (a {best['steps']}), "
          f"{len(c)} puntos, {h:.1f} h | {estado}")

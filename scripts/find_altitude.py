"""
Busca la altura fija mínima sin colisiones en el área de vuelo del escenario.
Recorre el área en líneas paralelas a x y a y (cada ESPACIADO metros) y
cuenta cuántas atraviesan algún edificio a cada altura candidata.

Ejecutar: python scripts/find_altitude.py 60 80 100 120 150
"""
import sys

import numpy as np

from sim_extension import adapter
from sim_extension.scenarios import get_scenario

ESPACIADO = 5.0   # m entre líneas
alturas = [float(a) for a in sys.argv[1:]] or [60, 80, 100, 120, 150]

sc = get_scenario("urban")
env = adapter.make_simulator(sc)
env.reset(seed=0)
u = env.unwrapped
x_min, x_max, y_min, y_max = sc.area or adapter.get_scene_area(u)
print(f"\nÁrea: x [{x_min:.0f}, {x_max:.0f}] | y [{y_min:.0f}, {y_max:.0f}]")

for h in alturas:
    bloqueadas = []
    for y in np.arange(y_min, y_max + 1e-9, ESPACIADO):
        if not u.rt.is_move_valid((x_min, y, h), (x_max, y, h)):
            bloqueadas.append(("y", y))
    for x in np.arange(x_min, x_max + 1e-9, ESPACIADO):
        if not u.rt.is_move_valid((x, y_min, h), (x, y_max, h)):
            bloqueadas.append(("x", x))
    total = int((y_max - y_min) / ESPACIADO) + int((x_max - x_min) / ESPACIADO) + 2
    print(f"Altura {h:6.1f} m: {len(bloqueadas):4d} de {total} líneas con colisión")
    for eje, v in bloqueadas[:5]:
        print(f"    ejemplo: línea {'y' if eje == 'y' else 'x'} = {v:.0f} m")
env.close()

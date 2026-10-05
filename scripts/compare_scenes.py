"""
Compara dos caracterizaciones de escenas (salidas de scene_survey.py) sobre el
área de servicio, lado a lado.
Uso:  python scripts/compare_scenes.py analysis/scenes/usach_propia.json analysis/scenes/usach_autores.json
"""
import json
import sys
from pathlib import Path

a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
na, nb = Path(sys.argv[1]).stem, Path(sys.argv[2]).stem
filas = [("fraccion_construida", "Fracción construida"), ("altura_media_m", "Altura media (m)"),
         ("altura_mediana_m", "Altura mediana (m)"), ("altura_p90_m", "Altura p90 (m)"),
         ("altura_max_m", "Altura máxima (m)"), ("fraccion_sobre_vuelo", "Fracción sobre la altura de vuelo")]
print(f"{'Área de servicio (1 km x 1 km)':38s} {na:>16s} {nb:>16s}")
for k, etiqueta in filas:
    print(f"{etiqueta:38s} {str(a['cuadrado_central'].get(k, '-')):>16s} {str(b['cuadrado_central'].get(k, '-')):>16s}")
for k, etiqueta in (("ms_por_paso", "Costo por paso (ms)"), ("sinr_db_media", "SINR media (dB)")):
    va, vb = a.get("simulador", {}).get(k, "-"), b.get("simulador", {}).get(k, "-")
    print(f"{etiqueta:38s} {str(va):>16s} {str(vb):>16s}")

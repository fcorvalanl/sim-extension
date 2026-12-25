"""Aplica en envs.py y scenarios.py los dos cambios que activan la zona de seguridad
común en simple_street_canyon (sim_extension/safe_zone.py). Se ejecuta UNA vez,
desde la raíz de sim-extension:

    python scripts/aplicar_zona_segura.py           # muestra los cambios y los aplica
    python scripts/aplicar_zona_segura.py --dry-run # solo los muestra

Si algún archivo no tiene la forma esperada, no cambia nada y dice qué editar a mano.
Si los cambios ya están, no hace nada.
"""
import argparse
import difflib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENVS = ROOT / "sim_extension" / "envs.py"
SCEN = ROOT / "sim_extension" / "scenarios.py"

ENVS_OLD = '    if sc.mobility != "default":\n'
ENVS_NEW = ('    if sc.mobility == "safe_zone":\n'
            '        # Zona de seguridad común por episodio; rutas que rodean los edificios (safe_zone.py)\n'
            '        from .safe_zone import Footprints, SafeZoneMobility\n'
            '        env = SafeZoneMobility(env, iface, sc.num_receivers,\n'
            '                               Footprints(Path(sc.scene_dir) / "footprints.json"))\n'
            '    elif sc.mobility != "default":\n')
READY_NEW = ('    if sc.mobility == "safe_zone":       # plantas de los edificios (scene_footprints.py)\n'
             '        return sc.scene_name is not None and (Path(sc.scene_dir or "") / "footprints.json").exists()\n')


def call_span(text, start):
    """Fin del paréntesis que abre en text[start] (cuenta paréntesis anidados)."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("paréntesis sin cerrar")


def patch_envs(src):
    if 'sc.mobility == "safe_zone"' in src:
        return src, "envs.py ya tiene la zona de seguridad"
    if src.count(ENVS_OLD) != 1:
        raise SystemExit("envs.py: no encontré la línea\n    if sc.mobility != \"default\":\n"
                         "Agregue a mano, antes de esa condición, el bloque de ENVS_NEW de este script.")
    if not re.search(r"^from pathlib import Path", src, re.M):
        src = src.replace('"""\n', '"""\nfrom pathlib import Path\n', 1) if src.startswith('"""') else \
            "from pathlib import Path\n" + src
    return src.replace(ENVS_OLD, ENVS_NEW), "envs.py: rama safe_zone agregada"


def patch_scenarios(src):
    msgs = []
    m = re.search(r'"simple_street_canyon"\s*:\s*Scenario\(', src)
    if not m:
        raise SystemExit('scenarios.py: no encontré la entrada "simple_street_canyon": Scenario(...).')
    open_at = m.end() - 1
    close_at = call_span(src, open_at)
    call = src[open_at:close_at + 1]
    if 'mobility="safe_zone"' in call:
        msgs.append("scenarios.py ya usa safe_zone en simple_street_canyon")
    else:
        if re.search(r"\bmobility\s*=", call) or re.search(r"\bscene_dir\s*=", call):
            raise SystemExit("scenarios.py: la entrada simple_street_canyon ya fija mobility o scene_dir; "
                             'cámbielos a mano a mobility="safe_zone" y scene_dir=<carpeta de la escena>.')
        d = 'scene_dir("simple_street_canyon")' if re.search(r"^def scene_dir\(", src, re.M) else \
            'str(REPO / "data" / "scenes" / "simple_street_canyon")'
        if d.startswith("str(REPO") and not re.search(r"^REPO\s*=", src, re.M):
            raise SystemExit("scenarios.py: no hay scene_dir() ni REPO; agregue scene_dir a mano.")
        new_call = call[:-1].rstrip() + f',\n        mobility="safe_zone", scene_dir={d})'
        src = src[:open_at] + new_call + src[close_at + 1:]
        msgs.append("scenarios.py: simple_street_canyon usa mobility=\"safe_zone\"")
    ready = re.search(r"^def is_ready\([\s\S]*?(?=^def |\Z)", src, re.M)
    if not ready or 'sc.mobility == "safe_zone"' not in ready.group(0):
        r = re.search(r'^def is_ready\([^\n]*\n([ \t]+"""[\s\S]*?"""[ \t]*\n)?', src, re.M)
        if not r:
            raise SystemExit("scenarios.py: no encontré def is_ready(...); agregue READY_NEW a mano.")
        src = src[:r.end()] + READY_NEW + src[r.end():]
        msgs.append("scenarios.py: is_ready reconoce safe_zone")
    if not re.search(r"^from pathlib import Path", src, re.M):
        raise SystemExit("scenarios.py: falta 'from pathlib import Path'.")
    return src, "; ".join(msgs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = []
    for path, fn in ((ENVS, patch_envs), (SCEN, patch_scenarios)):
        old = path.read_text()
        new, msg = fn(old)
        compile(new, str(path), "exec")                 # que siga siendo Python válido
        print(f"--- {msg}")
        sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                   str(path.relative_to(ROOT)), str(path.relative_to(ROOT))))
        out.append((path, old, new))
    if args.dry_run:
        print("\n(--dry-run: no se escribió nada)")
        return
    for path, old, new in out:
        if new != old:
            path.write_text(new)
    print("\nListo. Siga con: python -m pytest -q")


if __name__ == "__main__":
    main()

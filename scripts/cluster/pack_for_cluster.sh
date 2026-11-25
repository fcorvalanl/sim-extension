#!/usr/bin/env bash
# EN EL ESCRITORIO, antes de ir al clúster. Desde la raíz de sim-extension:
#   bash scripts/cluster/pack_for_cluster.sh
# Genera ../tesis_cluster_<fecha>.tar.gz con:
#   - sim-extension/ (sin resultados, registros, cachés ni wandb)
#   - Environment-drones/ (sin modificar, sin cachés)
#   - requirements_lock.txt (versiones exactas de este escritorio)
#   - VERSIONES.txt (commits de git y versión de Python, para la tesis)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)           # sim-extension
PARENT=$(dirname "$ROOT")
SIM=$PARENT/Environment-drones
[ -d "$SIM" ] || { echo "No encuentro $SIM"; exit 1; }
cd "$ROOT"

echo "1. Pruebas automáticas"
pytest -q -W "ignore::DeprecationWarning"

echo "2. Versiones exactas del entorno"
pip freeze --exclude-editable | grep -v "^-e " > requirements_lock.txt
python --version > VERSIONES.txt
echo "sim-extension: $(git rev-parse HEAD 2>/dev/null || echo sin-git) $(git status --porcelain 2>/dev/null | wc -l) archivos sin commit" >> VERSIONES.txt
echo "Environment-drones: $(git -C "$SIM" rev-parse HEAD 2>/dev/null || echo sin-git)" >> VERSIONES.txt
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >> VERSIONES.txt 2>/dev/null || true
cat VERSIONES.txt

echo "3. Empaquetando"
OUT=$PARENT/tesis_cluster_$(date +%Y%m%d).tar.gz
tar -czf "$OUT" -C "$PARENT" \
    --exclude='*/__pycache__' --exclude='*.pyc' --exclude='*/.pytest_cache' \
    --exclude='sim-extension/results*' --exclude='sim-extension/tuning*' \
    --exclude='sim-extension/analysis_smoke' --exclude='sim-extension/logs' \
    --exclude='sim-extension/wandb' --exclude='sim-extension/.venv*' \
    --exclude='Environment-drones/.git' --exclude='Environment-drones/Resultados/*' \
    sim-extension Environment-drones
ls -lh "$OUT"
echo "Copia este archivo al notebook o a un pendrive."

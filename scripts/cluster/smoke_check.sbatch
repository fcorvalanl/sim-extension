#!/usr/bin/env bash
# Prueba rápida del flujo completo EN EL CLÚSTER, antes de las corridas largas:
#   1. búsqueda de prueba (scripts/tune_smoke_all.sh)
#   2. entrenamiento + evaluación + análisis de prueba (scripts/pipeline_smoke_all.sh)
# Todo queda en tuning_smoke/, results_smoke/ y analysis_smoke/; nunca se mezcla
# con los resultados reales. Uso:  sbatch scripts/cluster/smoke_check.sbatch
#
#SBATCH --job-name=simext-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# AJUSTAR según tu clúster (descomenta si corresponde):
##SBATCH --partition=NOMBRE_PARTICION
##SBATCH --account=NOMBRE_CUENTA

set -u
source "${VENV:-$HOME/tesis/venv}/bin/activate"   # AJUSTAR o exportar VENV
export WANDB_MODE=offline

echo "=== Prueba rápida en $(hostname), GPU $CUDA_VISIBLE_DEVICES | $(date) ==="
rm -rf tuning_smoke                      # la búsqueda de prueba parte de cero
bash scripts/tune_smoke_all.sh
bash scripts/pipeline_smoke_all.sh
echo; echo "=== Resúmenes ==="
cat results_smoke/logs/tune_resumen.txt results_smoke/logs/pipeline_resumen.txt

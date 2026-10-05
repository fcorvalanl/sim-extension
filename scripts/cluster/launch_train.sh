#!/usr/bin/env bash
# Lanza entrenamiento + evaluación de todos los experimentos y, al final, el análisis.
# Uso, desde la raíz de sim-extension:
#   bash scripts/cluster/launch_train.sh [K]              # cuando la búsqueda ya terminó
#   bash scripts/cluster/launch_train.sh [K] --after-tune # espera a la última búsqueda lanzada
# Registra los identificadores en logs/launches.log.
set -eu
K=${1:-3}
mkdir -p logs

python scripts/cluster/make_experiments.py > scripts/cluster/experiments.txt
N=$(wc -l < scripts/cluster/experiments.txt)
echo "Experimentos: $N (lista en scripts/cluster/experiments.txt)"
cp scripts/cluster/experiments.txt "logs/experiments_$(date +%Y%m%d_%H%M%S).txt"

DEP=()
if [ "${2:-}" = "--after-tune" ]; then
    [ -f logs/last_tune_jobs ] || { echo "No hay logs/last_tune_jobs"; exit 1; }
    DEP=(--dependency=afterok:$(tr ' ' ':' < logs/last_tune_jobs))
    echo "Esperará a que terminen bien las búsquedas: $(cat logs/last_tune_jobs)"
fi

JOB=$(sbatch --parsable "${DEP[@]}" --array=0-$(( (N + K - 1) / K - 1 ))%4 \
      --export=ALL,K=$K,REQUIRE_TUNED=1 scripts/cluster/train_array.sbatch)
AN=$(sbatch --parsable --dependency=afterany:$JOB scripts/cluster/analyze.sbatch)
echo "Entrenamiento: $JOB | Análisis: $AN"
echo "$(date '+%F %T') | entrenamiento | K=$K N=$N | arreglo $JOB, análisis $AN | git $(git rev-parse --short HEAD 2>/dev/null || echo '-')" >> logs/launches.log

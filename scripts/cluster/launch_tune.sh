#!/usr/bin/env bash
# Lanza la búsqueda de hiperparámetros: un trabajo por agente (1 GPU, K trabajadores).
# Uso, desde la raíz de sim-extension:  bash scripts/cluster/launch_tune.sh [K] [ESCENARIO]
# Registra los identificadores en logs/launches.log y en logs/last_tune_jobs.
set -eu
K=${1:-3}
SCENARIO=${2:-simple_street_canyon}
mkdir -p logs
ids=()
for algo in dqn ppo envelope pgmorl; do
    id=$(sbatch --parsable --array=0-0 \
         --export=ALL,ALGO=$algo,K=$K,SCENARIO=$SCENARIO scripts/cluster/tune_array.sbatch)
    ids+=("$id")
    echo "Búsqueda $algo/$SCENARIO: trabajo $id"
done
echo "${ids[*]}" > logs/last_tune_jobs
echo "$(date '+%F %T') | búsqueda | K=$K escenario=$SCENARIO | trabajos ${ids[*]} | git $(git rev-parse --short HEAD 2>/dev/null || echo '-')" >> logs/launches.log
echo "Estado: python scripts/cluster/tune_status.py --scenario $SCENARIO"

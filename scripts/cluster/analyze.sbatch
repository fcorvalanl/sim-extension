#!/usr/bin/env bash
# Análisis comparativo de todos los experimentos (no usa GPU).
# Lanzarlo con dependencia del arreglo de entrenamiento, para que corra al final:
#   JOB=$(sbatch --parsable --array=... scripts/cluster/train_array.sbatch)
#   sbatch --dependency=afterany:$JOB scripts/cluster/analyze.sbatch
# afterany: corre aunque alguna tarea haya fallado; el análisis usa los
# evaluation.json que existan e informa cuántos entrenamientos encontró.
#
#SBATCH --job-name=simext-analyze
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00          # sin GPU, pero tu cuenta solo puede usar la partición GPU
#SBATCH --output=logs/%x_%j.out
# Clúster DIINF: partición GPU (2 nodos, 2 A30 y 48 CPU cada uno, 119 GiB).
# La cuenta (default) se asigna sola; la reserva, si existe, se pasa con
# export SBATCH_RESERVATION=gpu1 antes de lanzar (no va en este archivo).
#SBATCH --partition=GPU

set -u
source "${VENV:-$HOME/tesis/venv}/bin/activate"   # AJUSTAR o exportar VENV

for scenario in $(cut -d' ' -f2 scripts/cluster/experiments.txt | sort -u); do
    echo "=== Escenario $scenario ==="
    python training/analyze.py --scenario "$scenario"
done

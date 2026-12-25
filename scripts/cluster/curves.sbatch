#!/usr/bin/env bash
# Curvas de aprendizaje largas: varias corridas de training/curves.py en UNA GPU.
# Cada corrida es "agente:semilla". Todas corren en paralelo en la misma GPU.
#
# Uso, desde la raíz de sim-extension:
#   RUNS="ppo:0 ppo:1 pgmorl:0 pgmorl:1" sbatch scripts/cluster/curves.sbatch
# Opcionales: STEPS (150000), EVERY (5000), SCENARIO (simple_street_canyon),
#   EXTRA: argumentos más para curves.py; EXTRA="--defaults" = prueba de
#   convergencia con los valores por defecto, antes de la búsqueda.
# Resultado: curves/<escenario>/<agente>_seed<semilla>.json (se reescribe en cada
# validación) y el registro de cada corrida en logs/curves/.
#
#SBATCH --job-name=simext-curves
#SBATCH --partition=GPU
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8         # 8 y no 12: con 12 quedó en cola por CPU el 22-12
#SBATCH --mem=32G                 # 4 corridas: ~11-13 GB medidos con 4 procesos (23-12) + margen
#SBATCH --time=7-00:00:00
#SBATCH --exclude=xigpu01         # CUDA_ERROR_LAUNCH_FAILED en xigpu01 (07-12)
#SBATCH --output=logs/%x_%j.out

set -u
source "${VENV:-$HOME/tesis/venv}/bin/activate"   # AJUSTAR o exportar VENV
export WANDB_MODE=offline
export CUDA_CACHE_DISABLE=1                        # cachés fuera de $HOME (ver tune_array.sbatch)
export OPTIX_CACHE_PATH=/tmp/optix-$USER-$SLURM_JOB_ID
mkdir -p "$OPTIX_CACHE_PATH"
trap 'rm -rf "$OPTIX_CACHE_PATH"' EXIT

RUNS=${RUNS:?Falta RUNS, por ejemplo RUNS="ppo:0 ppo:1 pgmorl:0 pgmorl:1"}
STEPS=${STEPS:-150000}
EVERY=${EVERY:-5000}
SCENARIO=${SCENARIO:-simple_street_canyon}
read -ra LIST <<< "$RUNS"
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / ${#LIST[@]} > 0 ? SLURM_CPUS_PER_TASK / ${#LIST[@]} : 1 ))
mkdir -p logs/curves

echo "=== Curvas en $(hostname), GPU $CUDA_VISIBLE_DEVICES: $RUNS | $STEPS pasos, validación cada $EVERY | $(date) ==="
pids=()
for r in "${LIST[@]}"; do
    algo=${r%%:*}; seed=${r##*:}
    python training/curves.py --algo "$algo" --seed "$seed" --scenario "$SCENARIO" \
        --steps "$STEPS" --every "$EVERY" ${EXTRA:-} \
        > "logs/curves/${algo}_seed${seed}_${SLURM_JOB_ID}.log" 2>&1 &
    pids+=($!)
    sleep 60          # escalona el inicio, igual que la búsqueda
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "=== Fin $(date), estado $status ==="
exit $status

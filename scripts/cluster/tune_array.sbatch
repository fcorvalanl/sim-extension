#!/usr/bin/env bash
# Búsqueda de hiperparámetros con Optuna en el clúster.
# Cada tarea recibe una GPU y lanza K trabajadores del MISMO agente. Todos
# comparten el estudio (tuning/<escenario>/<algo>.journal) y se detienen
# cuando el estudio completa TUNE_TRIALS intentos.
#
# Uso, desde la raíz de sim-extension: bash scripts/cluster/launch_tune.sh 4
# (envía un trabajo por agente: una GPU por agente, K = 4 trabajadores en cada una).
# Si una tarea se corta, relanzarla continúa el mismo estudio.
#
#SBATCH --job-name=simext-tune
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=50G             # 2 por nodo: 100 de 119 GiB
#SBATCH --time=7-00:00:00         # 7 días: la partición no tiene límite (48 h cortó DQN y PPO el 04-12)
#SBATCH --output=logs/%x_%A_%a.out
# Clúster DIINF: partición GPU (2 nodos, 2 A30 y 48 CPU cada uno, 119 GiB).
# La cuenta (default) se asigna sola; la reserva, si existe, se pasa con
# export SBATCH_RESERVATION=gpu1 antes de lanzar (no va en este archivo).
#SBATCH --partition=GPU

set -u
source "${VENV:-$HOME/tesis/venv}/bin/activate"   # AJUSTAR o exportar VENV
export WANDB_MODE=offline

# Cachés de compilación en el disco LOCAL del nodo, una por trabajo, y no en $HOME
# (disco de red con cuota de archivos). Con 8 procesos, la caché de CUDA (~/.nv)
# llegó a 170 000 archivos y la de OptiX (~/.drjit/optix7cache.db) a 7,8 GB en un
# día, y ambas hacían más lento cada paso (03-12-2026).
export CUDA_CACHE_DISABLE=1
export OPTIX_CACHE_PATH=/tmp/optix-$USER-$SLURM_JOB_ID
mkdir -p "$OPTIX_CACHE_PATH"
trap 'rm -rf "$OPTIX_CACHE_PATH"' EXIT

ALGO=${ALGO:?Falta ALGO (dqn, ppo, envelope o pgmorl)}
SCENARIO=${SCENARIO:-simple_street_canyon}
K=${K:-3}
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / K ))
mkdir -p logs/tune

echo "=== Búsqueda $ALGO/$SCENARIO en $(hostname), GPU $CUDA_VISIBLE_DEVICES, $K trabajadores | $(date) ==="
# RECOVER=1: antes de empezar, marca como interrumpidos los intentos que quedaron
# "en curso" por un corte anterior de ESTE agente y pone en cola su repetición con
# los mismos hiperparámetros y la misma semilla. Solo si el trabajo anterior de este
# agente ya terminó, y en UN solo trabajo por agente (si se lanzan dos trabajos del
# mismo agente, el segundo va sin RECOVER y empieza después: --dependency=after:<id>+10).
if [ "${RECOVER:-0}" = "1" ]; then
    python training/tune.py --algo "$ALGO" --scenario "$SCENARIO" --recover
fi
pids=()
for i in $(seq 1 "$K"); do
    python training/tune.py --algo "$ALGO" --scenario "$SCENARIO" \
        > "logs/tune/${ALGO}_${SCENARIO}_task${SLURM_ARRAY_TASK_ID}_w${i}.log" 2>&1 &
    pids+=($!)
    sleep 60          # escalona el inicio: cada trabajador carga la escena y TensorFlow
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
python training/tune.py --algo "$ALGO" --scenario "$SCENARIO" --report
exit $status

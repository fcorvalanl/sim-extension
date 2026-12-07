#!/usr/bin/env bash
# Entrenamiento + evaluación en paralelo con un arreglo de trabajos de SLURM.
# Cada tarea del arreglo recibe una GPU y procesa K experimentos a la vez,
# tomados de experiments.txt (líneas K*i hasta K*i+K-1). Cada experimento:
#   1. entrena (training/train.py), salvo que ya exista el modelo;
#   2. evalúa (training/evaluate.py), salvo que ya exista evaluation.json.
# Así, si una tarea se interrumpe, al relanzarla solo se rehace lo que falta.
#
# Uso, desde la raíz de sim-extension:
#   N=$(wc -l < scripts/cluster/experiments.txt)
#   K=3                                   # experimentos por GPU (ver setup_check)
#   sbatch --array=0-$(( (N + K - 1) / K - 1 ))%4 \
#          --export=ALL,K=$K scripts/cluster/train_array.sbatch
#   (%4 = como máximo 4 tareas a la vez: las 4 GPU del clúster)
#
# Variables opcionales (con --export=ALL,...):
#   STEPS=300      reemplaza TOTAL_STEPS (solo para pruebas del flujo)
#   REQUIRE_TUNED=1  falla si falta tuning/<algo>_best.json, en vez de entrenar
#                    con los valores por defecto (lo usa launch_train.sh)
#   EPISODES=5     episodios de evaluación por política
#
#SBATCH --job-name=simext-train
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=55G             # 2 por nodo: 110 de 119 GiB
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

K=${K:-3}
STEPS=${STEPS:-}                              # vacío = TOTAL_STEPS de hyperparams.py
EPISODES=${EPISODES:-5}
REQUIRE_TUNED=${REQUIRE_TUNED:-0}
LIST=scripts/cluster/experiments.txt
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / K ))   # reparte los núcleos entre procesos

first=$(( SLURM_ARRAY_TASK_ID * K + 1 ))
last=$(( first + K - 1 ))
mkdir -p logs/train logs/eval

echo "=== Tarea $SLURM_ARRAY_TASK_ID en $(hostname), GPU $CUDA_VISIBLE_DEVICES: líneas $first-$last | $(date) ==="

# ¿Ya existe el modelo entrenado de este experimento?
trained() {
    local algo=$1 dir=$2
    case "$algo" in
        dqn|ppo)  [ -f "$dir/model.zip" ] ;;
        envelope) compgen -G "$dir/*.tar" > /dev/null ;;
        pgmorl)   [ -f "$dir/pgmorl_archive.pt" ] && [ -f "$dir/pgmorl_obs_norm.npz" ] ;;
    esac
}

# Entrena y luego evalúa un experimento. Devuelve 0 solo si ambos terminan bien.
run_experiment() {
    local algo=$1 scenario=$2 seed=$3
    local name="${algo}_${scenario}_seed${seed}"
    local dir="results/${scenario}/${algo}/seed${seed}"

    if [ -f "$dir/evaluation.json" ]; then
        echo "  $name: ya evaluado, se omite"
        return 0
    fi

    if [ "$REQUIRE_TUNED" = "1" ] && [ ! -f "tuning/${algo}_best.json" ]; then
        echo "  $name: ERROR, falta tuning/${algo}_best.json (¿terminó la búsqueda?)"
        return 1
    fi

    if trained "$algo" "$dir"; then
        echo "  $name: modelo existente, se omite el entrenamiento"
    else
        local args=(--algo "$algo" --scenario "$scenario" --seed "$seed")
        [ -n "$STEPS" ] && args+=(--steps "$STEPS")
        echo "  $name: entrenamiento, inicio $(date +%H:%M:%S)"
        if ! python training/train.py "${args[@]}" > "logs/train/${name}.log" 2>&1; then
            echo "  $name: ERROR en el entrenamiento (ver logs/train/${name}.log)"
            return 1
        fi
        echo "  $name: entrenamiento, fin $(date +%H:%M:%S)"
    fi

    echo "  $name: evaluación, inicio $(date +%H:%M:%S)"
    if ! python training/evaluate.py --algo "$algo" --scenario "$scenario" --seed "$seed" \
            --episodes "$EPISODES" > "logs/eval/${name}.log" 2>&1; then
        echo "  $name: ERROR en la evaluación (ver logs/eval/${name}.log)"
        return 1
    fi
    echo "  $name: evaluación, fin $(date +%H:%M:%S)"
}

pids=(); names=()
while read -r algo scenario seed; do
    [ -z "$algo" ] && continue
    run_experiment "$algo" "$scenario" "$seed" &
    pids+=($!); names+=("${algo}_${scenario}_seed${seed}")
done < <(sed -n "${first},${last}p" "$LIST")

status=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "Fin ${names[$i]}: OK $(date +%H:%M:%S)"
    else
        echo "Fin ${names[$i]}: con errores"; status=1
    fi
done
exit $status

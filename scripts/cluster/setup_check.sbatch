#!/usr/bin/env bash
# Verificación del entorno y medición del costo por paso en una GPU A30.
# Uso, desde la raíz de sim-extension:  sbatch scripts/cluster/setup_check.sbatch
#SBATCH --job-name=simext-check
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# AJUSTAR según tu clúster (descomenta si corresponde):
##SBATCH --partition=NOMBRE_PARTICION
##SBATCH --account=NOMBRE_CUENTA

set -u
source "${VENV:-$HOME/tesis/venv}/bin/activate"   # AJUSTAR o exportar VENV
export WANDB_MODE=offline
PROFILE_SCRIPT=scripts/profile_sim.py         # AJUSTAR si lo moviste a scripts/validacion/

echo "=== Nodo: $(hostname) | GPU: $CUDA_VISIBLE_DEVICES | $(date) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo; echo "=== 1. Pruebas automáticas ==="
pytest -q -W "ignore::DeprecationWarning"

echo; echo "=== 2. Costo por paso con un entrenamiento por GPU ==="
python "$PROFILE_SCRIPT" 60 1.0

echo; echo "=== 3. Rendimiento con varios procesos en la misma GPU ==="
# Para cada K, lanza K perfilados a la vez y reporta el tiempo por paso de cada uno.
# Rendimiento total = K / (tiempo por paso). El mejor K es el de mayor rendimiento.
mkdir -p logs/bench
for K in 1 2 3 4; do
    export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / K ))
    for i in $(seq 1 "$K"); do
        python "$PROFILE_SCRIPT" 60 1.0 > "logs/bench/k${K}_${i}.log" 2>&1 &
    done
    wait
    tiempos=$(grep -h "Paso completo" logs/bench/k${K}_*.log | awk '{print $3}' | paste -sd ' ')
    echo "K=$K procesos: ms por paso de cada uno = $tiempos"
    echo "$tiempos" | awk -v k="$K" '{s=0; for(i=1;i<=NF;i++) s+=$i; m=s/NF;
        printf "   -> rendimiento total: %.2f pasos/s (%.0f ms promedio)\n", k*1000/m, m}'
done
nvidia-smi

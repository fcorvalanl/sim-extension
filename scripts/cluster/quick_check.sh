#!/usr/bin/env bash
# EN EL CLÚSTER, en un nodo con GPU (~40-60 min). Reemplaza setup_check y smoke_check
# cuando hay poco tiempo. Desde la raíz de sim-extension:
#   srun -p GPU -A default --gres=gpu:A30:1 --cpus-per-task=12 --mem=48G --time=02:00:00 --pty bash   # sesión interactiva
#   bash scripts/cluster/quick_check.sh
# o sin sesión interactiva:
#   sbatch --gres=gpu:1 --cpus-per-task=12 --mem=48G --time=02:00:00 \
#          --output=logs/quick_check_%j.out scripts/cluster/quick_check.sh
set -u
source "${VENV:-$HOME/tesis/venv}/bin/activate"
export WANDB_MODE=offline
SCENARIO=${SCENARIO:-simple_street_canyon}
mkdir -p logs/bench
ok() { echo "   OK"; }
fail() { echo "   FALLÓ: $1"; FAILED=1; }
FAILED=0

echo "=== 0. Nodo $(hostname) | $(date) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo; echo "=== 1. Importaciones y GPU ==="
python - <<'P' && ok || fail "importaciones"
from env.environment.gymnasium_env import DroneEnv      # simulador antes que TensorFlow
import tensorflow as tf, torch, drjit as dr, mitsuba as mi, sionna.rt
print("   TensorFlow GPU:", tf.config.list_physical_devices("GPU"))
print("   torch CUDA:", torch.cuda.is_available(), torch.version.cuda)
print("   Mitsuba variante:", mi.variant())
import stable_baselines3, morl_baselines, mo_gymnasium, optuna
print("   SB3", stable_baselines3.__version__, "| optuna", optuna.__version__)
P

echo; echo "=== 2. Pruebas automáticas ==="
pytest -q -W "ignore::DeprecationWarning" && ok || fail "pytest"

echo; echo "=== 3. Escena $SCENARIO ==="
python -c "from sim_extension.scenarios import get_scenario as g; print('   Escena:', g('$SCENARIO').scene_name)"
python scripts/scene_heightmap.py "$SCENARIO" 2>/dev/null | sed 's/^/   /'
python scripts/find_altitude.py "$SCENARIO" && ok || fail "find_altitude"

echo; echo "=== 4. Costo por paso y procesos por GPU (K) ==="
for K in 1 2 3 4; do
    export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-12} / K ))
    for i in $(seq 1 "$K"); do
        python scripts/cluster/bench_env.py --scenario "$SCENARIO" --steps 40 \
            > "logs/bench/${SCENARIO}_k${K}_${i}.log" 2>&1 &
    done
    wait
    t=$(grep -h "Paso completo" logs/bench/${SCENARIO}_k${K}_*.log | awk '{print $3}' | paste -sd ' ')
    echo "K=$K: ms por paso de cada proceso = $t"
    echo "$t" | awk -v k="$K" 'NF{s=0; for(i=1;i<=NF;i++) s+=$i; m=s/NF;
        printf "   -> %.2f pasos/s en total (%.0f ms promedio)\n", k*1000/m, m}'
done
grep -h "Escenario" logs/bench/${SCENARIO}_k1_1.log
echo "   Elige el K con más pasos/s en total (si dos son parecidos, el menor)."

echo; echo "=== 5. Búsqueda de prueba con DQN (2 intentos x 300 pasos, ~15-25 min) ==="
python training/tune.py --algo dqn --scenario "$SCENARIO" --smoke > logs/quick_tune_dqn.log 2>&1 \
    && { tail -3 logs/quick_tune_dqn.log; ok; } || fail "tune.py (ver logs/quick_tune_dqn.log)"
# La prueba debe quedar en tuning_smoke/, nunca en tuning/ (si no, el estudio real la continuaría)
if [ -f "tuning/$SCENARIO/dqn.journal" ]; then
    echo "   ATENCIÓN: la prueba escribió en tuning/$SCENARIO/. Bórralo antes de lanzar:"
    echo "   rm -rf tuning/$SCENARIO tuning/dqn_best.json"
    FAILED=1
fi

echo; [ $FAILED -eq 0 ] && echo "TODO OK: se puede lanzar la búsqueda." || echo "HAY FALLAS: revisar antes de lanzar."

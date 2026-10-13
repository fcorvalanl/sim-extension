#!/usr/bin/env bash
# Verificación de trayectorias: evalúa en simple_street_canyon los agentes de
# prueba ya entrenados en Munich (results_smoke/urban/), sin reentrenar, y
# dibuja una trayectoria por política.
#   bash scripts/eval_canyon.sh            # episodios de 300 pasos
#   STEPS=60 bash scripts/eval_canyon.sh   # más corto
set -u
STEPS=${STEPS:-300}
mkdir -p results_smoke/logs
for algo in dqn ppo envelope pgmorl; do
    echo "=== $algo: inicio $(date +%H:%M:%S) ==="
    python training/evaluate.py --algo "$algo" --scenario simple_street_canyon --trained-on urban \
        --seed 0 --smoke --max-steps "$STEPS" 2>&1 | tee "results_smoke/logs/eval_canyon_$algo.log" \
        | grep -E "política|SE =|Frente|Error|Traceback"
    echo "=== $algo: fin $(date +%H:%M:%S) ==="
done
echo
echo "Huellas de los receptores (deben coincidir entre agentes):"
for algo in dqn ppo envelope pgmorl; do
    f="results_smoke/urban/$algo/seed0/evaluation_simple_street_canyon.json"
    [ -f "$f" ] && python -c "import json,sys; d=json.load(open('$f')); \
print('  $algo:', ' '.join(e['receivers_hash'] for e in d['policies'][0]['episodes']))"
done
echo
echo "Mapa de la escena (se calcula una vez):"
python scripts/scene_heightmap.py simple_street_canyon | sed "s/^/  /"
echo
echo "Figuras:"
for f in results_smoke/urban/*/seed0/trajectories_simple_street_canyon/*_seed10000.npz; do
    python scripts/plot_trajectory.py "$f" | sed 's/^/  /'
done

#!/usr/bin/env bash
# Evaluación de prueba de los cuatro agentes, sobre los modelos de results_smoke/.
# Ejecutar desde la raíz de sim-extension:  bash scripts/eval_smoke_all.sh

mkdir -p results_smoke/logs
resumen=results_smoke/logs/eval_resumen.txt
echo "Evaluación de prueba: $(date)" > "$resumen"

for algo in dqn ppo envelope pgmorl; do
    echo "=== $algo: inicio $(date +%H:%M:%S) ===" | tee -a "$resumen"
    python training/evaluate.py --algo "$algo" --scenario urban --seed 0 --smoke \
        2>&1 | tee "results_smoke/logs/eval_$algo.log"
    codigo=${PIPESTATUS[0]}
    echo "=== $algo: fin $(date +%H:%M:%S), código de salida $codigo ===" | tee -a "$resumen"
done

echo | tee -a "$resumen"
echo "Huellas de los receptores por agente (deben coincidir entre agentes):" | tee -a "$resumen"
for algo in dqn ppo envelope pgmorl; do
    archivo="results_smoke/urban/$algo/seed0/evaluation.json"
    if [ -f "$archivo" ]; then
        huellas=$(grep -o '"receivers_hash": "[a-f0-9]*"' "$archivo" | sort -u | cut -d'"' -f4 | paste -sd ' ')
        echo "  $algo: $huellas" | tee -a "$resumen"
    else
        echo "  $algo: sin evaluation.json" | tee -a "$resumen"
    fi
done
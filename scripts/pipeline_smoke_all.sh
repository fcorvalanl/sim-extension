#!/usr/bin/env bash
# Prueba rápida del flujo completo con los hiperparámetros de la búsqueda de prueba:
#   entrenamiento (con tuning_smoke/<algo>_best.json) -> evaluación -> análisis
# Requiere haber ejecutado antes:  bash scripts/tune_smoke_all.sh
# Ejecutar desde la raíz de sim-extension:  bash scripts/pipeline_smoke_all.sh
#
# Guarda:
#   results_smoke/logs/pipeline_train_<algo>.log   salida de cada entrenamiento
#   results_smoke/logs/pipeline_eval_<algo>.log    salida de cada evaluación
#   results_smoke/logs/pipeline_analyze.log        salida del análisis
#   results_smoke/logs/pipeline_resumen.txt        resumen de todo el flujo
# Reemplaza los resultados anteriores de results_smoke/urban/ y analysis_smoke/.
 
mkdir -p results_smoke/logs
resumen=results_smoke/logs/pipeline_resumen.txt
echo "Flujo de prueba con hiperparámetros ajustados: $(date)" > "$resumen"
 
for algo in dqn ppo envelope pgmorl; do
    if [ ! -f "tuning_smoke/${algo}_best.json" ]; then
        echo "$algo: falta tuning_smoke/${algo}_best.json (ejecuta antes tune_smoke_all.sh)" \
            | tee -a "$resumen"
        continue
    fi
    rm -rf "results_smoke/urban/$algo/seed0"        # parte de cero en cada prueba
 
    echo "=== $algo: entrenamiento, inicio $(date +%H:%M:%S) ===" | tee -a "$resumen"
    log="results_smoke/logs/pipeline_train_$algo.log"
    python training/train.py --algo "$algo" --scenario urban --steps 500 --smoke \
        --tuned-dir tuning_smoke 2>&1 | tee "$log"
    codigo=${PIPESTATUS[0]}
    echo "=== $algo: entrenamiento, fin $(date +%H:%M:%S), código $codigo ===" | tee -a "$resumen"
    grep -E "Hiperparámetros ajustados|Error|Traceback" "$log" | sed 's/^/    /' | tee -a "$resumen"
    [ "$codigo" -ne 0 ] && continue                  # sin modelo no hay evaluación
 
    echo "=== $algo: evaluación, inicio $(date +%H:%M:%S) ===" | tee -a "$resumen"
    log="results_smoke/logs/pipeline_eval_$algo.log"
    python training/evaluate.py --algo "$algo" --scenario urban --seed 0 --smoke 2>&1 | tee "$log"
    codigo=${PIPESTATUS[0]}
    echo "=== $algo: evaluación, fin $(date +%H:%M:%S), código $codigo ===" | tee -a "$resumen"
    grep -E "SE =|Frente|Error|Traceback" "$log" | sed 's/^/    /' | tee -a "$resumen"
done
 
echo "=== Análisis ===" | tee -a "$resumen"
python training/analyze.py --scenario urban --smoke 2>&1 | tee results_smoke/logs/pipeline_analyze.log \
    | tail -15 | sed 's/^/    /' | tee -a "$resumen"

#!/usr/bin/env bash
# Prueba rápida de la búsqueda de hiperparámetros (Optuna) de los cuatro agentes:
# 2 intentos de 300 pasos por agente, con episodios cortos.
# Ejecutar desde la raíz de sim-extension:  bash scripts/tune_smoke_all.sh
#
# Guarda:
#   results_smoke/logs/tune_<algo>.log    salida completa de cada búsqueda
#   results_smoke/logs/tune_resumen.txt   inicio, fin, código de salida y mejor intento
# Los estudios de prueba quedan en tuning_smoke/ y nunca se usan en los
# entrenamientos reales. Para repetir la prueba desde cero: rm -rf tuning_smoke
 
mkdir -p results_smoke/logs
resumen=results_smoke/logs/tune_resumen.txt
echo "Búsqueda de prueba: $(date)" > "$resumen"
 
for algo in dqn ppo envelope pgmorl; do
    log="results_smoke/logs/tune_$algo.log"
    echo "=== $algo: inicio $(date +%H:%M:%S) ===" | tee -a "$resumen"
    python training/tune.py --algo "$algo" --scenario urban --smoke 2>&1 | tee "$log"
    codigo=${PIPESTATUS[0]}
    echo "=== $algo: fin $(date +%H:%M:%S), código de salida $codigo ===" | tee -a "$resumen"
    # Líneas clave de la búsqueda: mejor intento, estados, avisos y errores
    grep -E "Mejor intento|Intentos por estado|Aviso|Error|Traceback" "$log" \
        | sed 's/^/    /' | tee -a "$resumen"
done

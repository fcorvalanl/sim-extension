#!/usr/bin/env bash
# Caracteriza las escenas urbanas candidatas incluidas en Sionna, en orden.
# Ejecutar desde la raíz de sim-extension:  bash scripts/scenes_survey_all.sh
# Resultados: analysis/scenes/<escena>.json | salida completa: results_smoke/logs/survey_<escena>.log
mkdir -p analysis/scenes results_smoke/logs
resumen=results_smoke/logs/survey_resumen.txt
echo "Caracterización de escenas: $(date)" > "$resumen"
for escena in munich etoile florence san_francisco; do
    echo "=== $escena: inicio $(date +%H:%M:%S) ===" | tee -a "$resumen"
    python scripts/scene_survey.py "$escena" --sim > "results_smoke/logs/survey_$escena.log" 2>&1
    echo "=== $escena: fin $(date +%H:%M:%S), código de salida $? ===" | tee -a "$resumen"
done

#!/usr/bin/env bash
# Pruebas rápidas de los cuatro agentes, en orden.
# Ejecutar desde la raíz de sim-extension:  bash scripts/smoke_all.sh

mkdir -p results_smoke/logs

for algo in dqn ppo envelope pgmorl; do
    echo "=== $algo: inicio $(date +%H:%M:%S) ==="
    python training/train.py --algo "$algo" --scenario urban --steps 500 --smoke \
        2>&1 | tee "results_smoke/logs/$algo.log"
    echo "=== $algo: fin $(date +%H:%M:%S), código de salida ${PIPESTATUS[0]} ==="
done
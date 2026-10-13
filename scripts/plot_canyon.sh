#!/usr/bin/env bash
# Dibuja las trayectorias ya evaluadas en simple_street_canyon, con la escena de fondo.
# No vuelve a evaluar: usa los .npz que dejó scripts/eval_canyon.sh.
#
#   bash scripts/plot_canyon.sh              # primer episodio (semilla 10000) de cada política
#   ALL=1 bash scripts/plot_canyon.sh        # todos los episodios
#   SCENE=urban RESULTS=results_smoke bash scripts/plot_canyon.sh   # otra escena
set -u -o pipefail
SCENE=${SCENE:-simple_street_canyon}
RESULTS=${RESULTS:-results_smoke}
TRAINED_ON=${TRAINED_ON:-urban}
 
if [ "$SCENE" = "$TRAINED_ON" ]; then
    DIR="trajectories"                  # evaluación en la misma escena del entrenamiento
else
    DIR="trajectories_$SCENE"           # evaluación en otra escena (--trained-on)
fi
PATTERN="*_seed10000.npz"
[ "${ALL:-0}" = "1" ] && PATTERN="*.npz"
 
echo "Mapa de la escena $SCENE (se calcula una vez y queda guardado):"
if ! python scripts/scene_heightmap.py "$SCENE"; then
    echo "No se pudo calcular el mapa de la escena; las figuras se harán sin escena."
    EXTRA="--no-scene"
else
    EXTRA=""
fi
echo
 
shopt -s nullglob
files=( "$RESULTS"/"$TRAINED_ON"/*/seed*/"$DIR"/$PATTERN )
if [ ${#files[@]} -eq 0 ]; then
    echo "No hay trayectorias en $RESULTS/$TRAINED_ON/*/seed*/$DIR/"
    echo "Ejecuta primero: bash scripts/eval_canyon.sh"
    exit 1
fi
 
echo "Figuras (${#files[@]}):"
fail=0
for f in "${files[@]}"; do
    if ! python scripts/plot_trajectory.py "$f" $EXTRA | sed 's/^/  /'; then
        echo "  Error con $f"
        fail=$((fail + 1))
    fi
done
echo
[ $fail -eq 0 ] && echo "Listo." || echo "Terminado con $fail error(es)."
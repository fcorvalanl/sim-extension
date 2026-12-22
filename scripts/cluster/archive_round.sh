#!/usr/bin/env bash
# Archiva una ronda de búsqueda y el entrenamiento que salió de ella, para los agentes
# indicados, antes de repetir su búsqueda. No borra nada: mueve.
#   tuning/<escenario>/<agente>.journal*, tuning/<escenario>/<agente>/  -> tuning/ronda<R>/<escenario>/
#   tuning/<agente>_best.json                                         -> tuning/ronda<R>/
#   results/<escenario>/<agente>/ (modelos, evaluaciones, trayectorias) -> results_ronda<R>/<escenario>/
#   analysis/<escenario>/ se COPIA a analysis_ronda<R>/<escenario>/ (es de los cuatro agentes)
# Sin mover results/, el nuevo entrenamiento se saltaría esos agentes: cada tarea omite
# los experimentos que ya tienen modelo y evaluación.
# Uso, desde la raíz de sim-extension, sin búsquedas ni entrenamientos en curso:
#   bash scripts/cluster/archive_round.sh 1 ppo envelope pgmorl
set -eu
R=${1:?Falta el número de ronda}; shift
[ $# -gt 0 ] || { echo "Faltan los agentes"; exit 1; }
SC=${SCENARIO:-simple_street_canyon}
if squeue -h -u "${USER:-$(id -un)}" -n simext-tune,simext-train -o %i | grep -q .; then
    echo "Hay búsquedas o entrenamientos en curso o en cola: no se archiva nada."; exit 1
fi
T=tuning/ronda$R
mkdir -p "$T/$SC" "results_ronda$R/$SC" "analysis_ronda$R" logs
for a in "$@"; do
    case "$a" in dqn|ppo|envelope|pgmorl) ;; *) echo "Agente desconocido: $a"; exit 1;; esac
    for f in tuning/"$SC"/"$a".journal*; do
        if [ -e "$f" ]; then mv -v "$f" "$T/$SC/"; fi
    done
    if [ -d "tuning/$SC/$a" ]; then mv -v "tuning/$SC/$a" "$T/$SC/"; fi
    if [ -f "tuning/${a}_best.json" ]; then mv -v "tuning/${a}_best.json" "$T/"; fi
    if [ -d "results/$SC/$a" ]; then mv -v "results/$SC/$a" "results_ronda$R/$SC/"; fi
done
if [ -d "analysis/$SC" ] && [ ! -d "analysis_ronda$R/$SC" ]; then cp -rv "analysis/$SC" "analysis_ronda$R/"; fi
echo "$(date '+%F %T') | archivada la ronda $R de: $* (tuning/ronda$R, results_ronda$R, analysis_ronda$R)" >> logs/launches.log
echo "Listo. Estado de la ronda archivada: python scripts/cluster/tune_status.py --dir $T"

#!/usr/bin/env bash
# Revisa que estén aplicadas todas las entregas y los cambios manuales.
# Desde la raíz de sim-extension:   bash scripts/cluster/check_pending.sh
# Cada línea dice OK o FALTA, y de qué entrega viene lo que falta.
set -u
ok=0; falta=0

# check <descripción> <archivo> <patrón (grep -E)> <entrega>
check() {
    if [ -f "$2" ] && grep -Eq -- "$3" "$2"; then
        printf "  OK     %s\n" "$1"; ok=$((ok + 1))
    else
        printf "  FALTA  %s  (%s)\n" "$1" "$4"; falta=$((falta + 1))
    fi
}
# check_not <descripción> <patrón> <entrega>: el patrón NO debe aparecer en el código
check_not() {
    local hits
    hits=$(grep -rEn --include='*.py' -- "$2" sim_extension training tests scripts 2>/dev/null)
    if [ -z "$hits" ]; then
        printf "  OK     %s\n" "$1"; ok=$((ok + 1))
    else
        printf "  FALTA  %s  (%s)\n" "$1" "$3"; echo "$hits" | sed 's/^/           /'
        falta=$((falta + 1))
    fi
}

echo "== potencia.zip =="
check "envs.py lee la potencia del trazador"      sim_extension/envs.py     "get_tx_power_dbm"         "potencia.zip: sim_extension/envs.py"
check "adapter.py tiene get_tx_power_dbm"         sim_extension/adapter.py  "def get_tx_power_dbm"     "potencia.zip: adapter_get_tx_power.py al final de adapter.py"

echo "== energia_trayectorias.zip =="
check "energy.py: modelo EARTH"                   sim_extension/energy.py   "bs_P0"                    "energia_trayectorias.zip: sim_extension/energy.py"
check "energy.py: hover_step_energy"              sim_extension/energy.py   "def hover_step_energy"    "energia_trayectorias.zip: sim_extension/energy.py"
check "tune.py usa hover_step_energy"             training/tune.py          "hover_step_energy"        "energia_trayectorias.zip: training/tune.py"
check "analyze.py usa hover_step_energy"          training/analyze.py       "hover_step_energy"        "energia_trayectorias.zip: training/analyze.py"
check "evaluate.py guarda trayectorias"           training/evaluate.py      "TRAJ_FIELDS"              "energia_trayectorias.zip: training/evaluate.py"
check "test_energy.py: prueba EARTH"              tests/test_energy.py      "test_communication_power_earth_pico" "energia_trayectorias.zip: tests/test_energy.py"
check_not "ya no se usa P_circ"                   "P_circ"                  "reemplazar por el modelo EARTH (ver líneas listadas)"

echo "== verificacion_canyon.zip =="
check "evaluate.py: --trained-on"                 training/evaluate.py      "--trained-on"             "verificacion_canyon.zip: training/evaluate.py"
check "evaluate.py: --max-steps"                  training/evaluate.py      "--max-steps"              "verificacion_canyon.zip: training/evaluate.py"
check "scene_heightmap.py"                        scripts/scene_heightmap.py "def load_or_compute"     "verificacion_canyon.zip: scripts/scene_heightmap.py"
check "plot_trajectory.py dibuja la escena"       scripts/plot_trajectory.py "def draw_scene"          "verificacion_canyon.zip: scripts/plot_trajectory.py"

echo "== registro_tune.zip =="
check "tune.py guarda la configuración completa" training/tune.py    "def run_config"           "registro_tune.zip: training/tune.py"

echo "== Cambios manuales =="
check "test_envs.py espera 7,2 J (EARTH)"         tests/test_envs.py        "6\.8 \+ 4\.0"             "CAMBIOS_MANUALES.md, punto 1"
check "scenarios.py: 20 dBm"                      sim_extension/scenarios.py "tx_power_dbm: float = 20" "CAMBIOS_MANUALES.md, punto 2"
check "scenarios.py: simple_street_canyon"        sim_extension/scenarios.py "\"simple_street_canyon\": *Scenario" "CAMBIOS_MANUALES.md, punto 2"
check "hyperparams.py: comentario REF_POINT"      training/hyperparams.py   "1,0427"                   "CAMBIOS_MANUALES.md, punto 1"
check "hyperparams.py: TUNE_SCENARIO"             training/hyperparams.py   "TUNE_SCENARIO *= *\"simple_street_canyon\"" "CAMBIOS_MANUALES.md, punto 3"
check "hyperparams.py: EXPERIMENT_SCENARIOS"      training/hyperparams.py   "EXPERIMENT_SCENARIOS *= *\[\"simple_street_canyon\"\]" "CAMBIOS_MANUALES.md, punto 3"

echo "== cluster_diinf.zip =="
for f in scripts/altitude_sweep.py scripts/cluster/{setup_env.sh,quick_check.sh,bench_env.py,launch_tune.sh,tune_array.sbatch,tune_status.py,pack_for_cluster.sh}; do
    check "$f" "$f" "." "cluster_diinf.zip"
done

echo
echo "Resultado: $ok OK, $falta FALTA."
[ $falta -eq 0 ] && echo "Todo aplicado. Siguiente paso: pytest -q" || exit 1

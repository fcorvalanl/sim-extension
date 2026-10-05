# Ejecución en el clúster (SLURM)

Todos los comandos se ejecutan desde la raíz de `sim-extension`, en el nodo de acceso.
Los trabajos usan como carpeta de trabajo la carpeta desde la que se lanzan.

## 0. Preparación (una sola vez)

1. Copiar al clúster `Environment-drones/` (sin modificar) y `sim-extension/` (versión final de git).
2. Crear el entorno virtual con Python 3.11 e instalar las versiones exactas:
   `python -m venv $HOME/tesis/venv && source $HOME/tesis/venv/bin/activate`
   `pip install -r requirements_lock.txt`
   (si `pycddlib` no compila por falta de GMP: `module load gmp`, si existe, o usar conda)
3. Recrear los dos archivos `.pth` (Environment-drones y sim-extension) dentro del entorno.
4. Si el entorno no está en `$HOME/tesis/venv`: `export VENV=/ruta/al/venv` antes de cada `sbatch`
   (los scripts usan `--export=ALL` o heredan el entorno).
5. Revisar `--partition` y `--account` en los `.sbatch` (`sinfo` muestra las particiones).
6. `mkdir -p logs`

## 1. Verificación y medición (~2-3 h)

    sbatch scripts/cluster/setup_check.sbatch

Revisar `logs/simext-check_<id>.out`: pruebas automáticas, ms por paso con 1 proceso y
rendimiento con 1, 2, 3 y 4 procesos por GPU. El mejor K es el de más pasos/s totales.

## 2. Prueba rápida del flujo completo (~3-6 h)

    sbatch scripts/cluster/smoke_check.sbatch

Debe terminar con código 0 en todas las etapas (ver los resúmenes al final del registro).

## 3. Decisiones (según los tiempos resultantes)

Con el costo por paso medido, ajustar en `training/hyperparams.py`:
`TOTAL_STEPS`, `SEEDS`, `TUNE_TRIALS`, `TUNE_STEPS`, `PGMORL_EVAL_EPISODES` (1 o 2) y,
si se usa 2, también `num_eval_episodes_for_front=2` de Envelope.
Guardar estos cambios en git antes de seguir.

## 4. Búsqueda de hiperparámetros (~1-2 días)

    bash scripts/cluster/launch_tune.sh 3          # K=3 trabajadores por GPU

Estado en cualquier momento (no carga el simulador, apto para el nodo de acceso):

    python scripts/cluster/tune_status.py

Al terminar quedan `tuning/<algo>_best.json`. Si un trabajo se corta, relanzarlo
continúa el estudio.

## 5. Entrenamiento y evaluación (~días)

Cuando la búsqueda terminó:

    bash scripts/cluster/launch_train.sh 3

O lanzarlo de inmediato, para que espere a que la búsqueda termine bien:

    bash scripts/cluster/launch_train.sh 3 --after-tune

El lanzador genera la lista de experimentos, guarda una copia fechada en `logs/`,
lanza el arreglo con `REQUIRE_TUNED=1` (falla si falta `tuning/<algo>_best.json`
en vez de entrenar con los valores por defecto) y el análisis al final.
Cada lanzamiento queda registrado en `logs/launches.log`, con la versión de git.
Si una tarea se corta, relanzar el mismo arreglo retoma solo lo que falta.

Prueba corta previa opcional:

    sbatch --array=0-0 --export=ALL,K=2,STEPS=300,EPISODES=1 scripts/cluster/train_array.sbatch

## 6. Seguimiento

    squeue -u $USER                    # trabajos en cola y en ejecución
    sacct -j <id> --format=JobID,State,Elapsed,MaxRSS
    tail -f logs/train/<algo>_<escenario>_seed<k>.log
    scancel <id>                       # cancelar

## 7. Traer los resultados

`results/`, `analysis/`, `tuning/`, `logs/` y `wandb/`.

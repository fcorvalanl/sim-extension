# sim-extension

Extensión de [Environment-drones](RUTA_O_URL_DEL_SIMULADOR) para comparar aprendizaje por
refuerzo **mono-objetivo** (DQN, PPO) y **multiobjetivo** (Envelope Q-Learning, PGMORL) en la
planificación de trayectorias de un UAV que actúa como estación base (UAV-BS), con dos
objetivos en conflicto: **eficiencia espectral** y **consumo energético**.

La extensión **no modifica el simulador**: lo envuelve con *wrappers* de Gymnasium que agregan
el modelo energético, las recompensas, la observación del agente, el control del vuelo y la
movilidad de los receptores.

> Desarrollado como parte de la tesis de magíster TÍTULO DE LA TESIS, Universidad de
> Santiago de Chile, 2026. Autora: . Profesor guía: .

---

## Qué agrega al simulador

| Componente | Archivo | Descripción |
|---|---|---|
| Modelo energético | `sim_extension/energy.py` | Propulsión de ala rotatoria (Zeng et al., 2019) y comunicación |
| Eficiencia espectral | `sim_extension/spectral.py` | Shannon por receptor y criterios de agregación |
| Recompensas | `sim_extension/rewards.py` | Escalar (razón SE/energía) y vectorial (MO-Gymnasium) |
| Control del vuelo | `sim_extension/actions.py` | Velocidad horizontal a altura fija, con control PI de altura |
| Observación | `sim_extension/observations.py` | Posición y velocidad del UAV, receptores y su SE |
| Movilidad | `sim_extension/mobility.py` | Rutas por la red peatonal: normal y evacuación |
| Escenarios | `sim_extension/scenarios.py` | Escena, entorno y movilidad de cada escenario |
| Mantenimiento | `sim_extension/maintenance.py` | Corrige una fuga de memoria del trazado de rayos |
| Conexión | `sim_extension/adapter.py` | Único módulo que conoce la API del simulador |

Pila de wrappers, de abajo hacia arriba:

```
DroneEnv → [ReceiverRoutes] → JitCacheFlush → MetricsWrapper → ReceiverObservation
        → VelocityAction → [DiscreteAction] → ScalarRewardWrapper | VectorRewardWrapper
```

## Estructura del repositorio

```
sim-extension/
├── sim_extension/      extensión del simulador (paquete de Python)
├── training/           búsqueda de hiperparámetros, entrenamiento, evaluación y análisis
├── scripts/            construcción de escenas, validación y pruebas
│   └── cluster/        trabajos de SLURM y lanzadores
├── data/scenes/        escenas propias, red peatonal y zonas de seguridad
├── tests/              pruebas automáticas
├── requirements_lock.txt
└── README.md
```

## Requisitos

- Linux (probado en Ubuntu), Python 3.11 y una GPU NVIDIA con controlador reciente.
- Environment-drones en una carpeta **junto a** `sim-extension`:

```
carpeta/
├── Environment-drones/
└── sim-extension/
```

## Instalación

Se usan dos entornos virtuales: uno para los experimentos y otro, separado, para construir
escenas (así las librerías de mapas no alteran las versiones de los experimentos).

```bash
# Entorno de experimentos
python3.11 -m venv ~/tesis/venv
source ~/tesis/venv/bin/activate
pip install -r requirements_lock.txt     # si pycddlib no compila: sudo apt install libgmp-dev

# Hacer importables el simulador y la extensión (archivos .pth)
python -c "import sysconfig, pathlib; sp = pathlib.Path(sysconfig.get_paths()['purelib']); \
(sp / 'environment_drones.pth').write_text(str(pathlib.Path('../Environment-drones').resolve())); \
(sp / 'sim_extension.pth').write_text(str(pathlib.Path('.').resolve()))"

# Entorno de construcción de escenas
python3.11 -m venv ~/tesis/venv-escenas
source ~/tesis/venv-escenas/bin/activate
pip install osmnx geopandas trimesh pyproj mapbox_earcut
```

## Verificación rápida

```bash
source ~/tesis/venv/bin/activate
pytest -W "ignore::DeprecationWarning"   # pruebas automáticas
bash scripts/tune_smoke_all.sh           # búsqueda de prueba
bash scripts/pipeline_smoke_all.sh       # entrenamiento, evaluación y análisis de prueba
```

## Escenarios

| Escenario | Escena | Movilidad |
|---|---|---|
| `usach` | USACH y su entorno (Estación Central, Santiago) | Normal (punto de paso aleatorio) |
| `usach_evac` | USACH y su entorno | Evacuación hacia zonas de seguridad |
| `urban` | Múnich (incluida en Sionna) | Del simulador (desarrollo y validación) |

Construir la escena de la USACH desde OpenStreetMap:

```bash
source ~/tesis/venv-escenas/bin/activate
python scripts/build_scene.py data/scenes/usach/config.json
python scripts/build_scene.py data/scenes/usach/config.json --zones-only   # zonas de seguridad
```

Las alturas de los edificios se corrigen en `data/scenes/usach/height_overrides.json`.
Validar la escena y la altura de vuelo:

```bash
source ~/tesis/venv/bin/activate
python scripts/scene_survey.py data/scenes/usach/scene.xml --area data/scenes/usach --sim
python scripts/find_altitude.py usach 100 110 120
```

## Flujo de un experimento

```bash
# 1. Búsqueda de hiperparámetros (Optuna)
python training/tune.py --algo envelope --scenario usach

# 2. Entrenamiento (usa tuning/<algo>_best.json si existe)
python training/train.py --algo envelope --scenario usach --seed 0

# 3. Evaluación con el protocolo común (mismas semillas para todos los agentes)
python training/evaluate.py --algo envelope --scenario usach --seed 0

# 4. Análisis: hipervolumen, distancia al punto utópico, dominancia y pruebas estadísticas
python training/analyze.py --scenario usach
```

Los hiperparámetros, el presupuesto y las semillas están en `training/hyperparams.py`.

## Ejecución en un clúster (SLURM)

Ver `scripts/cluster/README.md`. En resumen:

```bash
sbatch scripts/cluster/setup_check.sbatch       # verificación y costo por paso
bash scripts/cluster/launch_tune.sh 3 usach     # búsqueda de hiperparámetros
bash scripts/cluster/launch_train.sh 3          # entrenamiento, evaluación y análisis
```

## Reproducibilidad

- `requirements_lock.txt` fija las versiones exactas de todas las librerías.
- Cada entrenamiento guarda en `config.json` sus hiperparámetros, escenario, parámetros
  físicos, semilla y el origen de sus hiperparámetros ajustados.
- Cada escena guarda sus datos originales, la fecha de descarga y el origen de cada altura.
- `logs/launches.log` registra cada lanzamiento en el clúster con la versión de git.

## Correcciones a librerías externas

La extensión corrige en tiempo de ejecución, sin modificar las librerías instaladas, estos
problemas de MORL-Baselines 1.3.0 (`training/agents.py`, `training/pgmorl_utils.py`):

- El registro en Weights & Biases ignora el modo sin conexión.
- La memoria priorizada de Envelope recibe tensores de la GPU que no puede procesar.
- PGMORL evalúa con observaciones sin normalizar y no guarda sus estadísticas de normalización.
- PGMORL evalúa cada política con 5 episodios por defecto (se reduce a 1).

Y del simulador:

- La caché de programas del trazado de rayos crece sin límite (`maintenance.py`).
- Las posiciones actuales de los receptores se leen desde la escena de Sionna (`adapter.py`).

## Limitaciones conocidas

- El modelo energético ignora la energía de las correcciones de altura (< 3 m).
- La mayoría de las alturas de edificios de OpenStreetMap son estimadas; las más
  influyentes se corrigen manualmente.
- DQN y Envelope usan acciones discretas; PPO y PGMORL, continuas.

## Datos y licencias

- Datos de edificios y calles: © colaboradores de OpenStreetMap, licencia ODbL.
- LICENCIA DEL CÓDIGO: (por definir, por ejemplo MIT).

## Cómo citar

> NOMBRE (2026). TÍTULO DE LA TESIS. Tesis de magíster, Universidad de Santiago de Chile.

## Referencias principales

- Zeng, Y., Xu, J., & Zhang, R. (2019). Energy minimization for wireless communication with
  rotary-wing UAV. *IEEE Transactions on Wireless Communications*, 18(4), 2329–2345.
- Hoydis, J., et al. (2023). Sionna RT: Differentiable ray tracing for radio propagation modeling.
- Tai, J. J., et al. (2023). PyFlyt: UAV simulation environments for reinforcement learning research.
- Felten, F., et al. (2023). A toolkit for reliable benchmarking and research in multi-objective
  reinforcement learning. *NeurIPS 2023*.
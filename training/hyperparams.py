"""Hiperparámetros y presupuesto de entrenamiento (1.2: replicabilidad).
Los valores marcados en TUNE se ajustan con Optuna (tune.py); el resto queda fijo."""
 
# Tipo de acción por agente: DQN y Envelope solo admiten acciones discretas;
# PPO y PGMORL trabajan con acciones continuas.
ACTION_MODE = {"dqn": "discrete", "ppo": "continuous",
               "envelope": "discrete", "pgmorl": "continuous"}
 
# Dispositivo de las redes neuronales. Stable-Baselines3 recomienda la CPU
# para PPO con redes MLP; PGMORL usa PPO internamente. Sionna usa la GPU
# en todos los casos.
DEVICE = {"dqn": "cuda", "ppo": "cpu", "envelope": "cuda", "pgmorl": "cpu"}
 
# Arquitectura de las redes: igual dentro de cada pareja de comparación, para
# que las diferencias entre enfoques no se deban al tamaño de la red.
#   DQN y Envelope: la red por defecto de Envelope (4 capas de 256). Envelope
#     necesita esa capacidad porque su red recibe además la preferencia y
#     aprende valores para todas las preferencias a la vez.
#   PPO y PGMORL: 2 capas de 64, el valor por defecto de ambas librerías.
NET_ARCH_VALUE = [256, 256, 256, 256]
NET_ARCH_POLICY = [64, 64]
 
# Presupuesto: ~1,25 s por paso con Sionna RT -> 50 000 pasos ≈ 17 h por entrenamiento
TOTAL_STEPS = 50_000
SEEDS = 5                   # con menos de 5, Mann-Whitney no puede dar p < 0,05
 
HYPERPARAMS = {
    "dqn": dict(learning_rate=1e-4, buffer_size=50_000, batch_size=64, gamma=0.99,
                learning_starts=1_000, exploration_fraction=0.3,
                target_update_interval=1_000,
                policy_kwargs=dict(net_arch=NET_ARCH_VALUE)),
    "ppo": dict(learning_rate=3e-4, n_steps=1_024, batch_size=64, gamma=0.99,
                gae_lambda=0.95, clip_range=0.2,
                policy_kwargs=dict(net_arch=dict(pi=NET_ARCH_POLICY, vf=NET_ARCH_POLICY))),
    "envelope": dict(learning_rate=3e-4, buffer_size=50_000, batch_size=64, gamma=0.99,
                     initial_epsilon=1.0, final_epsilon=0.05,
                     net_arch=NET_ARCH_VALUE),
    # PGMORL ejecuta SIEMPRE el calentamiento completo y al menos una generación
    # evolutiva, sin importar total_timesteps. Su presupuesto real es:
    #   (warmup + generaciones × evolutionary_iterations) × steps_per_iteration
    #   × num_envs × pop_size
    # Con estos valores: (6 + 2 × 5) × 512 × 1 × 6 = 49 152 pasos.
    # La población debe ser >= 4: su modelo de predicción necesita 4 muestras.
    "pgmorl": dict(num_envs=1,                # un solo simulador (memoria de la GPU)
                   pop_size=6,
                   warmup_iterations=6,
                   steps_per_iteration=512,
                   evolutionary_iterations=5,
                   num_minibatches=8,         # lotes de 512 / 8 = 64 transiciones
                   gamma=0.99,                # igual que los demás agentes
                   net_arch=NET_ARCH_POLICY),
}
 
# Punto de referencia del hipervolumen, en el espacio de los retornos
# DESCONTADOS (gamma = 0,99) de episodios de 300 pasos, que es donde
# morl-baselines evalúa el frente: [eficiencia espectral, -energía normalizada].
# Peor caso: SE = 0, y vuelo estacionario todo el episodio:
#   Energía normalizada por paso en hover: (168,48 + 7,2) / 168,48 = 1,0427          ====> EXPLICAR MEJOR
#   (propulsión + comunicación EARTH con 20 dBm, dividido por E_ref = P_hover * dt)
#   -1,0427 x suma(0,99^t, t < 300) = -1,0427 x 95,1 = -99,2  ->  se usa -100.
#   Válido mientras la comunicación no supere ~8,7 W; si la supera, bajar REF_POINT.
# Si cambia gamma de algún agente multiobjetivo, hay que recalcularlo.
REF_POINT = [0.0, -100.0]
 
# Argumentos de train() que controlan la evaluación durante el entrenamiento.
# Cada evaluación del frente de Envelope cuesta preferencias × episodios × 300
# pasos: con 10 × 1 son 3 000 pasos (~1 h). PGMORL evalúa a su población al
# inicio, tras el calentamiento y tras cada generación (4 veces en total).
TRAIN_KWARGS = {
    "envelope": dict(eval_freq=25_000, num_eval_weights_for_front=10,
                     num_eval_episodes_for_front=1),
    "pgmorl": dict(),
}
 
# ---------------------------------------------------------------------------
# Búsqueda de hiperparámetros con Optuna (training/tune.py).
# Igual para los cuatro agentes: mismos intentos y mismos pasos por intento.
# ---------------------------------------------------------------------------
TUNE_TRIALS = 16            # intentos por agente
TUNE_STEPS = 15_000         # pasos de entrenamiento por intento
TUNE_REPORTS = 3            # validaciones intermedias (permiten la poda)
VAL_SEED_BASE = 20_000      # semillas de validación (evaluación final: 10 000+)
VAL_EPISODES_MONO = 2       # episodios de validación para DQN y PPO
VAL_WEIGHTS_ENVELOPE = 5    # preferencias de validación para Envelope
 
# Estructura de PGMORL durante la búsqueda: (4 + 2 × 3) × 256 × 1 × 6 = 15 360 pasos
TUNE_PGMORL_STRUCTURE = dict(steps_per_iteration=256, warmup_iterations=4,
                             evolutionary_iterations=3, num_minibatches=4)
 
# ---------------------------------------------------------------------------
# Pruebas rápidas (--smoke). Nunca se usan en los experimentos reales.
# Los episodios se acortan a SMOKE_MAX_STEPS para que las evaluaciones duren
# minutos y no horas. Los resultados se guardan en results_smoke/.
# ---------------------------------------------------------------------------
SMOKE_MAX_STEPS = 30
 
SMOKE_OVERRIDES = {
    "dqn": dict(learning_starts=50),
    "ppo": dict(n_steps=64, batch_size=32),
    "envelope": dict(),
    # Población de 6, igual que la real (con menos de 4, PGMORL falla).
    "pgmorl": dict(pop_size=6, warmup_iterations=1, steps_per_iteration=64,
                   evolutionary_iterations=1, num_minibatches=2),
}
 
SMOKE_TRAIN_KWARGS = {
    "envelope": dict(eval_freq=250, num_eval_weights_for_front=2,
                     num_eval_episodes_for_front=1),
    "pgmorl": dict(),
}

# Episodios por política en las evaluaciones internas de PGMORL. MORL-Baselines
# usa 5 por defecto (4 evaluaciones x 6 políticas x 5 x 300 = 36 000 pasos por
# entrenamiento). Con 1: 7 200 pasos. Igual en la búsqueda y en el entrenamiento.
PGMORL_EVAL_EPISODES = 1


# ---------------------------------------------------------------------------
# Escenarios de los experimentos (make_experiments.py incluye solo los listos)
# y escenario de la búsqueda de hiperparámetros.
# ---------------------------------------------------------------------------
TUNE_SCENARIO = "simple_street_canyon"            # escenario de la búsqueda de hiperparámetros
EXPERIMENT_SCENARIOS = ["simple_street_canyon"]   # por ahora, solo el escenario simple
"""Construcción de los cuatro agentes sobre los entornos de sim_extension."""
# El simulador debe importarse antes que cualquier librería que cargue
# TensorFlow; si no, Sionna puede perder la GPU.
import env.environment.gymnasium_env  # noqa: F401
 
import os
 
import gymnasium as gym
import morl_baselines.common.morl_algorithm as _morl_algorithm
import morl_baselines.common.prioritized_buffer as _prioritized_buffer
import numpy as np
import torch
 
import sim_extension  # noqa: F401  (registra los entornos)
from hyperparams import ACTION_MODE, DEVICE, SMOKE_MAX_STEPS
from sim_extension.envs import make_env
 
MONO = ("dqn", "ppo")
MULTI = ("envelope", "pgmorl")
 
 
# ---------------------------------------------------------------------------
# Correcciones de morl-baselines 1.3.0 en tiempo de ejecución.
# No modifican la librería instalada.
# ---------------------------------------------------------------------------
def _force_wandb_mode():
    """morl-baselines llama a setup_wandb sin el parámetro `mode`, cuyo valor
    por defecto es "online", e ignora WANDB_MODE. Se fuerza WANDB_MODE
    (por defecto, "offline")."""
    mode = os.environ.get("WANDB_MODE", "offline")
    for cls in vars(_morl_algorithm).values():
        if isinstance(cls, type) and "setup_wandb" in vars(cls):
            original = cls.setup_wandb
 
            def setup_wandb(self, *args, _original=original, **kwargs):
                if len(args) >= 5:      # por si algún algoritmo pasa el modo por posición
                    args = args[:4] + (mode,) + args[5:]
                else:
                    kwargs["mode"] = mode
                return _original(self, *args, **kwargs)
 
            cls.setup_wandb = setup_wandb
 
 
def _fix_per_cuda():
    """Envelope entrega a update_priorities índices y prioridades como tensores
    en la GPU, pero la memoria priorizada los procesa con NumPy."""
    def to_numpy(x):
        return x.detach().cpu().numpy() if torch.is_tensor(x) else x
 
    for cls in vars(_prioritized_buffer).values():
        if isinstance(cls, type) and "update_priorities" in vars(cls):
            original = cls.update_priorities
 
            def update_priorities(self, idxes, priorities, _original=original):
                return _original(self, to_numpy(idxes), to_numpy(priorities))
 
            cls.update_priorities = update_priorities
 
 
_force_wandb_mode()
_fix_per_cuda()
 
 
# ---------------------------------------------------------------------------
# Entornos
# ---------------------------------------------------------------------------
def env_id(scenario: str, multi: bool, smoke: bool = False) -> str:
    """Id del entorno registrado. En pruebas rápidas registra (una vez) una
    variante con episodios de SMOKE_MAX_STEPS pasos. Se hace con un id propio
    porque PGMORL crea sus entornos a partir del id, sin argumentos extra."""
    base = f"SimExt-{scenario.capitalize()}-{'MO' if multi else 'SO'}-v0"
    if not smoke:
        return base
    smoke_id = base.replace("-v0", "-Smoke-v0")
    if smoke_id not in gym.registry:
        spec = gym.spec(base)
        gym.register(id=smoke_id, entry_point=spec.entry_point,
                     kwargs={**spec.kwargs, "max_steps": SMOKE_MAX_STEPS})
    return smoke_id
 
 
def eval_env(algo, scenario, smoke=False):
    return make_env(scenario=scenario, reward="vector", action_mode=ACTION_MODE[algo],
                    max_steps=SMOKE_MAX_STEPS if smoke else None)
 
 
# ---------------------------------------------------------------------------
# Agentes
# ---------------------------------------------------------------------------
def build_mono(algo, scenario, hp, seed, out, smoke=False):
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.monitor import Monitor
 
    env = gym.make(env_id(scenario, multi=False, smoke=smoke), action_mode=ACTION_MODE[algo])
    env = Monitor(env, filename=str(out / "monitor"), info_keywords=("E_total", "SE"))
    Algo = DQN if algo == "dqn" else PPO
    return Algo("MlpPolicy", env, device=DEVICE[algo], seed=seed, verbose=1,
                tensorboard_log=str(out / "tb"), **hp)
 
 
def build_multi(algo, scenario, hp, seed, ref_point, smoke=False):
    if algo == "envelope":
        import mo_gymnasium as mo_gym
        from morl_baselines.multi_policy.envelope.envelope import Envelope
        env = mo_gym.make(env_id(scenario, multi=True, smoke=smoke),
                          action_mode=ACTION_MODE[algo])
        return Envelope(env, device=DEVICE[algo], seed=seed, log=True, **hp)
    # PGMORL crea sus propios entornos desde el id (acción continua por defecto)
    # PGMORL suma el origen a cada evaluación y recorta en cero
    # (pgmorl.py, línea 268): debe ser el punto de referencia
    # con el signo opuesto, para que las evaluaciones queden positivas.
    #origin=-np.array(ref_point)
    from morl_baselines.multi_policy.pgmorl.pgmorl import PGMORL
    return PGMORL(env_id=env_id(scenario, multi=True, smoke=smoke),
                  origin=-np.array(ref_point), device=DEVICE[algo], seed=seed, log=True, **hp)
 
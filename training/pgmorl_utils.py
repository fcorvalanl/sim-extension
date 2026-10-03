"""
Utilidades para PGMORL (MORL-Baselines 1.3.0).
 
PGMORL entrena con un entorno envuelto en NormalizeObservation: estandariza
cada componente de la observación con medias y varianzas calculadas durante el
entrenamiento, y recorta el resultado a [-10, 10]. Sus redes esperan, por lo
tanto, observaciones normalizadas.
 
Dos consecuencias, que este módulo corrige sin modificar la librería:
  1. El entorno de evaluación que recibe PGMORL no tiene esa normalización:
     sus evaluaciones internas (que guían la selección de preferencias)
     alimentarían las redes con observaciones en otra escala.
  2. Las estadísticas de normalización no se guardan con las redes: sin ellas,
     las políticas no pueden evaluarse después del entrenamiento.
"""
from types import SimpleNamespace
 
import gymnasium as gym
import numpy as np
 
OBS_CLIP = 10.0          # el mismo recorte que aplica PGMORL al entrenar
 
 
def find_obs_normalizer(vec_env):
    """Busca el wrapper NormalizeObservation dentro del entorno de PGMORL."""
    env = vec_env.envs[0]
    while env is not None:
        if isinstance(env, gym.wrappers.NormalizeObservation):
            return env
        env = getattr(env, "env", None)
    raise RuntimeError("No se encontró NormalizeObservation en el entorno de PGMORL.")
 
 
class FrozenObsNormalization(gym.ObservationWrapper):
    """Aplica la normalización de observaciones de PGMORL sin actualizarla.
    `stats` debe tener atributos `mean` y `var`. Si es el objeto obs_rms del
    entorno de entrenamiento, sigue sus estadísticas a medida que cambian."""
 
    def __init__(self, env, stats, epsilon=1e-8):
        super().__init__(env)
        self.stats, self.epsilon = stats, epsilon
        self.observation_space = gym.spaces.Box(-OBS_CLIP, OBS_CLIP,
                                                shape=env.observation_space.shape,
                                                dtype=np.float32)
 
    def observation(self, obs):
        z = (np.asarray(obs, dtype=np.float64) - self.stats.mean) / np.sqrt(self.stats.var + self.epsilon)
        return np.clip(z, -OBS_CLIP, OBS_CLIP).astype(np.float32)
 
 
def wrap_eval_env(eval_env, pgmorl_agent):
    """Entorno de evaluación con la misma normalización (en vivo) que el de entrenamiento."""
    norm = find_obs_normalizer(pgmorl_agent.env)
    return FrozenObsNormalization(eval_env, norm.obs_rms, getattr(norm, "epsilon", 1e-8))
 
 
def load_obs_stats(path):
    data = np.load(path)
    return SimpleNamespace(mean=data["mean"], var=data["var"]), float(data["epsilon"])
 
 
def save_pgmorl(agent, out):
    """PGMORL no tiene método save. Guarda:
      - pgmorl_archive.pt     redes del frente de Pareto, con preferencia y evaluación
      - pgmorl_population.pt  redes de la población final
      - pgmorl_obs_norm.npz   estadísticas de normalización de observaciones"""
    import torch
 
    def pack(policies, evaluations=None):
        items = []
        for i, pol in enumerate(policies):
            net = getattr(pol, "networks", None)
            if net is None:
                raise AttributeError("La política de PGMORL no tiene el atributo 'networks'. "
                                     f"Atributos disponibles: {sorted(vars(pol))}")
            items.append({
                "weights": np.asarray(pol.np_weights, dtype=float).tolist(),
                "evaluation": (None if evaluations is None
                               else np.asarray(evaluations[i], dtype=float).tolist()),
                "networks": net,
            })
        return items
 
    archive = agent.archive
    individuals = getattr(archive, "individuals", None)
    if individuals is None:
        raise AttributeError("El archivo de Pareto de PGMORL no tiene 'individuals'. "
                             f"Atributos disponibles: {sorted(vars(archive))}")
    torch.save(pack(individuals, archive.evaluations), out / "pgmorl_archive.pt")
    torch.save(pack(agent.agents), out / "pgmorl_population.pt")
 
    norm = find_obs_normalizer(agent.env)
    np.savez(out / "pgmorl_obs_norm.npz", mean=norm.obs_rms.mean, var=norm.obs_rms.var,
             count=norm.obs_rms.count, epsilon=getattr(norm, "epsilon", 1e-8))
    print(f"PGMORL: guardadas {len(individuals)} políticas del frente de Pareto, "
          f"{len(agent.agents)} de la población final y la normalización de "
          f"observaciones en {out}")

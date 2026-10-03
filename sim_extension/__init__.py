"""
sim_extension: extensión de Environment-drones para aprendizaje por refuerzo
mono y multiobjetivo, sin modificar el código del simulador.

Módulos:
  adapter       conexión con la API del simulador (único módulo dependiente de él)
  energy        1.1.1 modelo de consumo energético de propulsión y comunicación
  spectral      1.1.2 agregación de la eficiencia espectral entre receptores
  rewards       1.1.3 interfaces de recompensa escalar y vectorial (MO-Gymnasium)
  actions       1.2   acciones a altura fija (continuas y discretas)
  observations  1.2   observación del agente (dron + receptores)
  scenarios     1.2   escenarios urbano y suburbano
  envs          construcción y registro de los entornos

Al importar el paquete se registran, por escenario, un entorno mono-objetivo
(SO) y uno multiobjetivo (MO), por ejemplo SimExt-Urban-MO-v0. El tipo de
acción se elige al crearlos: gym.make(id, action_mode="discrete").
"""
import gymnasium as gym

from .scenarios import SCENARIOS

for _name in SCENARIOS:
    _tag = _name.capitalize()
    gym.register(id=f"SimExt-{_tag}-SO-v0", entry_point="sim_extension.envs:make_env",
                 kwargs={"scenario": _name, "reward": "scalar"})
    gym.register(id=f"SimExt-{_tag}-MO-v0", entry_point="sim_extension.envs:make_env",
                 kwargs={"scenario": _name, "reward": "vector"})

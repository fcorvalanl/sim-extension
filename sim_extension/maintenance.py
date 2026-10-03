"""
Mantenimiento de la memoria de la GPU durante la simulación.
 
Sionna RT usa Dr.Jit para trazar rayos. Dr.Jit compila un programa de GPU por
cada consulta distinta y lo guarda en una caché. En Environment-drones, las
coordenadas de cada receptor quedan escritas como constantes en esos programas,
así que cada nueva posición de un peatón genera un programa nuevo. La caché
crece ~2,4 MiB por paso y agota una GPU de 4 GB en unos 260 pasos.
 
Vaciar las cachés cada 25 pasos mantiene la memoria estable sin costo medible
en el tiempo por paso (ver Anexo, scripts/memory_trend.py).
"""
import gymnasium as gym
 
 
class JitCacheFlush(gym.Wrapper):
    """Vacía las cachés de Dr.Jit cada `every` pasos y en cada reinicio.
    Las cachés son de todo el proceso: un solo wrapper cubre también otros
    simuladores del mismo proceso (por ejemplo, el de evaluación)."""
 
    def __init__(self, env, every=25):
        super().__init__(env)
        self.every = every
        self._steps = 0
        self.flushes = 0
        try:
            import drjit
            self._dr = drjit
        except ImportError:          # sin Dr.Jit (pruebas con simulador ficticio)
            self._dr = None
 
    def _flush(self):
        if self._dr is not None:
            self._dr.flush_kernel_cache()
            self._dr.flush_malloc_cache()
        self.flushes += 1
 
    def reset(self, **kwargs):
        self._flush()
        return self.env.reset(**kwargs)
 
    def step(self, action):
        out = self.env.step(action)
        self._steps += 1
        if self._steps % self.every == 0:
            self._flush()
        return out

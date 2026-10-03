"""1.1.4 Validación del vaciado periódico de las cachés de Dr.Jit."""
import numpy as np
 
from sim_extension.maintenance import JitCacheFlush
 
 
class _FakeDrJit:
    def __init__(self):
        self.kernel = 0
        self.malloc = 0
 
    def flush_kernel_cache(self):
        self.kernel += 1
 
    def flush_malloc_cache(self):
        self.malloc += 1
 
 
def test_flush_every_n_steps_and_on_reset(fake_sim):
    env = JitCacheFlush(fake_sim, every=25)
    env._dr = _FakeDrJit()
    env.reset(seed=0)                                  # 1 vaciado
    for _ in range(60):                                # pasos 25 y 50: 2 vaciados
        env.step(np.array([0.0, 0.0, 0.0, 0.0]))
    assert env._dr.kernel == 3 and env._dr.malloc == 3
 
 
def test_render_mode_is_accepted(fake_sim, fake_scenario):
    from sim_extension.envs import make_env
    env = make_env(fake_scenario, reward="vector", simulator=fake_sim,
                   render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (4 + 3 * 3,)

"""
Comportamiento de la movilidad de los receptores en el simulador.
Guardar en sim-extension/scripts/ y ejecutar:  python scripts/mobility_test.py
 
Responde tres preguntas antes de implementar la evacuación:
  A. Con la movilidad por defecto, ¿los receptores se detienen al llegar a su
     meta, o eligen otra? (Si se detienen, el escenario "normal" se volvería
     estático después de unos minutos.)
  B. ¿Se pueden fijar posiciones iniciales y metas propias en cada episodio,
     asignando _manual_rx_pos y _manual_rx_goals antes de reset()?
  C. Con metas propias, ¿los receptores llegan y se quedan en ellas?
"""
import numpy as np
 
from env.environment.gymnasium_env import DroneEnv
import drjit as dr       # noqa: E402  (vaciado de cachés: evita la fuga de memoria)
 
PASOS = 150          # 150 s de simulación
CADA = 15
QUIETO = 0.1         # m/s: bajo esto, un receptor se considera detenido
 
 
def estado(u):
    # Posiciones ACTUALES: la movilidad las escribe en los receptores de Sionna
    # (rt.rx_list); los objetos de u.receptores conservan solo la posición inicial.
    pos = np.array([np.asarray(rx.position, dtype=float).ravel()[:2] for rx in u.rt.rx_list])
    metas = np.asarray(u.mobility_manager.sfm_goals_2d, dtype=float)
    return pos, metas
 
 
def seguir(env, titulo):
    u = env.unwrapped
    pos, metas = estado(u)
    print(f"\n=== {titulo} ===")
    print(f"  distancia inicial a la meta: media {np.linalg.norm(pos - metas, axis=1).mean():.0f} m")
    hover = np.zeros(4, dtype=np.float32)
    prev = pos
    for t in range(1, PASOS + 1):
        env.step(hover)
        if t % 25 == 0:
            dr.flush_kernel_cache()
            dr.flush_malloc_cache()
        if t % CADA == 0:
            pos, metas_ahora = estado(u)
            vel = np.linalg.norm(pos - prev, axis=1) / CADA
            dist = np.linalg.norm(pos - metas_ahora, axis=1)
            cambio = np.linalg.norm(metas_ahora - metas, axis=1) > 1.0
            print(f"  t={t:3d}s  rapidez media {vel.mean():4.2f} m/s | detenidos {np.mean(vel < QUIETO):4.0%} "
                  f"| a <2 m de su meta {np.mean(dist < 2.0):4.0%} | metas cambiadas {cambio.sum()}")
            prev = pos
    return estado(u)
 
 
env = DroneEnv(mode_set_vuelo=6, step_durations=1.0, run_metrics=False,
               drone_start=(0.0, 0.0, 100.0))
 
# A. Movilidad por defecto
env.reset(seed=10_000)
u = env.unwrapped
ini_obj = np.array([[r.x, r.y] for r in u.receptores], dtype=float)
inicio_a, metas_a = estado(env.unwrapped)
fin_a, _ = seguir(env, "A. Movilidad por defecto")
fin_obj = np.array([[r.x, r.y] for r in u.receptores], dtype=float)
print(f"  desplazamiento total según rt.rx_list: media {np.linalg.norm(fin_a - inicio_a, axis=1).mean():.1f} m")
print(f"  desplazamiento total según u.receptores: media {np.linalg.norm(fin_obj - ini_obj, axis=1).mean():.1f} m")
 
# B y C. Posiciones y metas propias: se usan puntos válidos de la prueba A
# (inicios en espacio libre), y cada receptor recibe como meta el inicio de otro.
n = len(inicio_a)
starts = [(float(x), float(y), 1.5) for x, y in inicio_a]
goals = [(float(x), float(y), 1.5) for x, y in np.roll(inicio_a, 1, axis=0)]
u = env.unwrapped
u._manual_rx_pos, u._manual_rx_goals = starts, goals
env.reset(seed=10_001)
pos_b, metas_b = estado(u)
ok_pos = np.allclose(pos_b, np.array(starts)[:, :2], atol=0.5)
ok_meta = np.allclose(metas_b, np.array(goals)[:, :2], atol=0.5)
print(f"\n=== B. Asignación manual ===\n  posiciones iniciales aplicadas: {ok_pos} | metas aplicadas: {ok_meta}")
seguir(env, "C. Metas propias")
env.close()

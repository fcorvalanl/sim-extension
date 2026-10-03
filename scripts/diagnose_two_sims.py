"""
Diagnóstico del error de OptiX (OPTIX_ERROR_PIPELINE_LINK_ERROR).
Guardar en sim-extension/scripts/ y ejecutar las dos variantes, una a la vez:
 
    python scripts/diagnose_two_sims.py same       # dos simuladores, un proceso
    python scripts/diagnose_two_sims.py separate   # dos simuladores, dos procesos
 
Interpretación:
  - 'same' falla y 'separate' funciona  -> conflicto de dos escenas en un mismo
    proceso (Dr.Jit/OptiX). Ocurriría también en el clúster.
  - ambas fallan                          -> falta de memoria en la GPU de 4 GB.
  - ninguna falla                         -> la causa es otra; revisar con más detalle.
"""
import multiprocessing as mp
import subprocess
import sys
import time
 
import numpy as np
 
PASOS = 40
 
 
def memoria_gpu():
    salida = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True).stdout.strip()
    return salida
 
 
def crear_simulador():
    from env.environment.gymnasium_env import DroneEnv
    env = DroneEnv(mode_set_vuelo=6, step_durations=1.0, run_metrics=True,
                   drone_start=(0.0, 0.0, 100.0))
    env.reset(seed=0)
    return env
 
 
def accion(rng):
    """Velocidad horizontal aleatoria moderada; sin giro ni velocidad vertical."""
    vx, vy = rng.uniform(-3.0, 3.0, size=2)
    return np.array([vx, vy, 0.0, 0.0], dtype=np.float32)
 
 
def mismo_proceso():
    print("Creando simulador A...")
    a = crear_simulador()
    print(f"  Memoria GPU: {memoria_gpu()}")
    print("Creando simulador B en el MISMO proceso...")
    b = crear_simulador()
    print(f"  Memoria GPU: {memoria_gpu()}")
    rng = np.random.default_rng(0)
    for t in range(PASOS):
        a.step(accion(rng))
        b.step(accion(rng))
        if t % 5 == 4:
            print(f"  paso {t + 1:2d}: ambos OK | Memoria GPU: {memoria_gpu()}", flush=True)
    print("RESULTADO: dos simuladores en el mismo proceso funcionaron.")
 
 
def trabajador(nombre, cola):
    try:
        env = crear_simulador()
        rng = np.random.default_rng(hash(nombre) % 2**32)
        for t in range(PASOS):
            env.step(accion(rng))
            if t % 5 == 4:
                print(f"  [{nombre}] paso {t + 1:2d} OK", flush=True)
        cola.put((nombre, "OK"))
    except Exception as e:                 # los errores de Dr.Jit abortan sin excepción
        cola.put((nombre, f"ERROR: {e!r}"))
 
 
def procesos_separados():
    ctx = mp.get_context("spawn")          # procesos limpios, sin heredar CUDA
    cola = ctx.Queue()
    procesos = [ctx.Process(target=trabajador, args=(n, cola)) for n in ("A", "B")]
    for p in procesos:
        p.start()
    while any(p.is_alive() for p in procesos):
        time.sleep(15)
        print(f"  Memoria GPU: {memoria_gpu()}", flush=True)
    for p in procesos:
        p.join()
    codigos = {p.name: p.exitcode for p in procesos}
    resultados = [cola.get() for _ in range(cola.qsize())] if not cola.empty() else []
    print(f"Códigos de salida: {codigos}")
    print(f"Resultados: {resultados}")
    if all(c == 0 for c in codigos.values()):
        print("RESULTADO: dos simuladores en procesos separados funcionaron.")
    else:
        print("RESULTADO: al menos un proceso falló (código distinto de 0).")
 
 
if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else "same"
    print(f"Memoria GPU inicial: {memoria_gpu()}")
    if modo == "same":
        mismo_proceso()
    elif modo == "separate":
        procesos_separados()
    else:
        sys.exit("Uso: python scripts/diagnose_two_sims.py [same|separate]")
 
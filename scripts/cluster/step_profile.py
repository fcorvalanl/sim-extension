"""
¿En qué se va el tiempo de cada paso? Mide el reinicio y cada paso del entorno
completo, y compara variantes del vaciado de cachés de Dr.Jit (JitCacheFlush):

  base       vacía kernels y memoria cada 25 pasos (lo que usa el entrenamiento)
  cada100    vacía kernels y memoria cada 100 pasos
  memoria25  vacía solo la memoria (malloc) cada 25 pasos; los kernels compilados se conservan
  nunca      no vacía nada (solo para comparar; puede acumular memoria)

Cada variante corre en un proceso aparte, con la misma semilla y acciones al azar.
Uso, desde la raíz de sim-extension, dentro de la asignación de un trabajo en curso:
  srun --jobid=<id> --overlap python scripts/cluster/step_profile.py --steps 150
Tarda unos 10-20 min (4 variantes). No modifica nada.
"""
import argparse
import json
import os
import subprocess
import sys
import time

VARIANTS = {"base": (25, "ambos"), "cada100": (100, "ambos"),
            "memoria25": (25, "memoria"), "nunca": (10**9, "ambos")}


def gpu_mem_mb(pid):
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            p, m = [x.strip() for x in line.split(",")]
            if int(p) == pid:
                return float(m)
    except Exception:
        pass
    return float("nan")


def run_one(name, scenario, steps, seed):
    import numpy as np
    import psutil
    every, what = VARIANTS[name]
    import sim_extension.envs as envs
    import sim_extension.maintenance as mnt
    envs.JIT_FLUSH_EVERY = every
    if what == "memoria":
        def _flush(self):
            if self._dr is not None:
                self._dr.flush_malloc_cache()
            self.flushes += 1
        mnt.JitCacheFlush._flush = _flush
    env = envs.make_env(scenario, reward="vector", action_mode="continuous")
    proc = psutil.Process()
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter(); env.reset(seed=seed); t_reset1 = time.perf_counter() - t0
    times = []
    for _ in range(steps):
        a = rng.uniform(-1, 1, 2).astype(np.float32)
        t0 = time.perf_counter(); env.step(a); times.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); env.reset(seed=seed + 1); t_reset2 = time.perf_counter() - t0
    after = [times[i] for i in range(len(times)) if i > 0 and i % every == 0]   # paso siguiente a un vaciado
    rest = [times[i] for i in range(len(times)) if not (i > 0 and i % every == 0)]
    t = np.array(times)
    res = dict(variante=name, cada=every if every < 10**9 else None, vacia=what,
               reinicio_1_s=round(t_reset1, 2), reinicio_2_s=round(t_reset2, 2),
               paso_medio_s=round(float(t.mean()), 3), paso_mediana_s=round(float(np.median(t)), 3),
               paso_p90_s=round(float(np.percentile(t, 90)), 3), paso_max_s=round(float(t.max()), 3),
               primeros10_s=round(float(t[:10].mean()), 3), ultimos50_s=round(float(t[-50:].mean()), 3),
               tras_vaciado_s=round(float(np.mean(after)), 3) if after else None,
               resto_s=round(float(np.mean(rest)), 3),
               rss_gb=round(proc.memory_info().rss / 2**30, 2), gpu_mb=gpu_mem_mb(os.getpid()),
               cpu_s_por_paso=round((proc.cpu_times().user + proc.cpu_times().system) / (steps + 2), 3))
    env.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="simple_street_canyon")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        print("RESULT " + json.dumps(run_one(args.one, args.scenario, args.steps, args.seed)), flush=True)
        return
    print(f"Hilos visibles: {os.cpu_count()} | OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} | "
          f"DRJIT_LIBOPTIX_PATH={'sí' if os.environ.get('DRJIT_LIBOPTIX_PATH') else 'no'}", flush=True)
    rows = []
    for v in args.variants:
        print(f"== {v} ==", flush=True)
        p = subprocess.run([sys.executable, __file__, "--one", v, "--scenario", args.scenario,
                            "--steps", str(args.steps), "--seed", str(args.seed)],
                           capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            print("\n".join(p.stderr.strip().splitlines()[-15:]))
            continue
        r = json.loads(line[0][7:]); rows.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    print("\nvariante   paso medio  mediana   p90   tras vaciado  resto  reinicio  CPU s/paso  RSS GB  GPU MB")
    for r in rows:
        print(f"{r['variante']:10s} {r['paso_medio_s']:9.3f} {r['paso_mediana_s']:8.3f} {r['paso_p90_s']:6.3f} "
              f"{(r['tras_vaciado_s'] or float('nan')):11.3f} {r['resto_s']:7.3f} {r['reinicio_2_s']:8.2f} "
              f"{r['cpu_s_por_paso']:10.3f} {r['rss_gb']:7.2f} {r['gpu_mb']:7.0f}")


if __name__ == "__main__":
    main()

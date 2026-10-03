"""
Diagnóstico del error "Cannot find at least 4 neighbors" de PGMORL.
Ejecuta la misma prueba rápida que train.py, pero registra cada muestra que
entra al modelo de predicción y cuántas son distintas al momento de usarlo.
No modifica morl-baselines: envuelve sus métodos en tiempo de ejecución.
 
Ejecutar desde la raíz de sim-extension:
    python scripts/debug_pgmorl.py 2>&1 | tee results_smoke/logs/pgmorl_debug.log
"""
import sys
from pathlib import Path
 
import numpy as np
 
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
 
import agents  # noqa: E402,F401  (carga el simulador primero y aplica los parches)
import morl_baselines.multi_policy.pgmorl.pgmorl as _pgmorl  # noqa: E402
 
 
def _instrument():
    for cls in vars(_pgmorl).values():
        if isinstance(cls, type) and "predict_next_evaluation" in vars(cls):
            original_add = cls.add
            original_predict = cls.predict_next_evaluation
 
            def add(self, weight, eval_before, eval_after, _orig=original_add):
                print(f"[MUESTRA] peso={np.round(weight, 3)} "
                      f"antes={np.round(eval_before, 6)} después={np.round(eval_after, 6)}",
                      flush=True)
                return _orig(self, weight, eval_before, eval_after)
 
            def predict(self, weight_candidate, policy_eval, _orig=original_predict):
                total = len(self.next_performance)
                distintas = len(set(map(tuple, self.next_performance)))
                print(f"[PREDICCIÓN] muestras={total} | 'después' distintas={distintas} | "
                      f"candidata={np.round(policy_eval, 6)}", flush=True)
                return _orig(self, weight_candidate, policy_eval)
 
            cls.add = add
            cls.predict_next_evaluation = predict
            print(f"Instrumentada la clase {cls.__name__}", flush=True)
 
 
_instrument()
 
import train  # noqa: E402
 
sys.argv = ["train.py", "--algo", "pgmorl", "--scenario", "urban",
            "--steps", "500", "--smoke"]
train.main()

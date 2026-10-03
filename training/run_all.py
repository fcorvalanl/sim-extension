"""Lanza todos los experimentos: agentes x escenarios listos x semillas.
Ejemplo: python training/run_all.py"""

# El simulador debe importarse antes que cualquier librería que cargue
# TensorFlow (morl_baselines lo hace); si no, Sionna pierde la GPU.
import env.environment.gymnasium_env  # noqa: F401

import argparse
import subprocess
import sys
from pathlib import Path

from agents import MONO, MULTI
from hyperparams import SEEDS, TOTAL_STEPS
from sim_extension.scenarios import SCENARIOS

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=SEEDS)
ap.add_argument("--steps", type=int, default=TOTAL_STEPS)
args = ap.parse_args()

listos = [n for n, sc in SCENARIOS.items() if sc.scene_name is not None]
train = Path(__file__).with_name("train.py")
for scenario in listos:
    for algo in MONO + MULTI:
        for seed in range(args.seeds):
            print(f"\n=== {scenario} | {algo} | seed {seed} ===")
            subprocess.run([sys.executable, str(train), "--algo", algo,
                            "--scenario", scenario, "--seed", str(seed),
                            "--steps", str(args.steps)], check=True)

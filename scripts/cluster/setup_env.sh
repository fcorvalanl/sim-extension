#!/usr/bin/env bash
# EN EL CLÚSTER (nodo de acceso), una sola vez. Desde la raíz de sim-extension:
#   bash scripts/cluster/setup_env.sh            # crea $HOME/tesis/venv
#   VENV=/otra/ruta bash scripts/cluster/setup_env.sh
# Crea un entorno con Python 3.11, instala requirements_lock.txt y registra
# sim-extension y Environment-drones en el entorno (archivos .pth).
# Si el clúster no tiene Python 3.11, lo instala con micromamba en $HOME (sin root),
# junto con GMP, que necesita pycddlib (dependencia de morl-baselines).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SIM=$(dirname "$ROOT")/Environment-drones
VENV=${VENV:-$HOME/tesis/venv}
MAMBA_ROOT=${MAMBA_ROOT:-$HOME/micromamba}
BASE=$MAMBA_ROOT/envs/py311

[ -d "$SIM" ] || { echo "No encuentro $SIM (debe estar junto a sim-extension)"; exit 1; }
[ -f "$ROOT/requirements_lock.txt" ] || { echo "Falta requirements_lock.txt"; exit 1; }

# 1. Python 3.11 + GMP: siempre desde micromamba, para no depender de los módulos del clúster
if [ ! -x "$BASE/bin/python" ]; then
    echo "== Instalando micromamba y Python 3.11 en $MAMBA_ROOT =="
    mkdir -p "$MAMBA_ROOT/bin"
    if [ ! -x "$MAMBA_ROOT/bin/micromamba" ]; then
        curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
            | tar -xvj -C "$MAMBA_ROOT" bin/micromamba
    fi
    "$MAMBA_ROOT/bin/micromamba" create -y -r "$MAMBA_ROOT" -n py311 -c conda-forge \
        python=3.11 gmp
fi
"$BASE/bin/python" --version

# 2. Entorno virtual sobre ese Python
if [ ! -x "$VENV/bin/python" ]; then
    echo "== Creando $VENV =="
    "$BASE/bin/python" -m venv "$VENV"
    # pycddlib se enlaza con libgmp en tiempo de ejecución
    echo "export LD_LIBRARY_PATH=$BASE/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}" >> "$VENV/bin/activate"
fi
source "$VENV/bin/activate"
python -m pip install -q --upgrade pip wheel

# 3. Paquetes. torch con CUDA 12.8 viene del índice de PyTorch.
echo "== Instalando requirements_lock.txt (puede tardar 20-40 min y ocupar ~10 GB) =="
export CFLAGS="-I$BASE/include" LDFLAGS="-L$BASE/lib"
pip install -r "$ROOT/requirements_lock.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu128

# 4. sim-extension y Environment-drones importables desde cualquier carpeta
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
echo "$SIM"  > "$SITE/environment_drones.pth"
echo "$ROOT" > "$SITE/sim_extension.pth"
python -c "import sim_extension, env.environment.gymnasium_env; print('Importaciones OK')"
echo
echo "Listo. Activar con: source $VENV/bin/activate"

#!/usr/bin/env bash
# Install only into this portfolio; shared Isaac installations stay untouched.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIM="${ISAAC_SIM_ROOT:-/opt/isaac-sim-standalone-4.5.0-linux-x86_64}"
mkdir -p "$ROOT/.runtime" "$ROOT/.work"
LAB="$ROOT/.runtime/IsaacLab"
if [[ ! -d "$LAB/.git" ]]; then
  git clone --depth 1 --branch v2.0.2 https://github.com/isaac-sim/IsaacLab.git "$LAB"
fi
[[ "$(git -C "$LAB" rev-parse HEAD)" == b5fa0eb031a2413c182eeb54fa3a9295e8fd867c ]]
# Upstream imports every optional RL backend unconditionally. This project
# uses RSL-RL only; patch only the task-local clone, with an exact pinned edit.
"$SIM/python.sh" - "$LAB" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1]) / "source/isaaclab_rl/isaaclab_rl/__init__.py"
s = p.read_text()
before = "from . import rl_games, rsl_rl, sb3, skrl"
after = "from . import rsl_rl"
assert before in s or after in s
p.write_text(s.replace(before, after))
PY
if [[ ! -e "$LAB/_isaac_sim" ]]; then ln -s "$SIM" "$LAB/_isaac_sim"; fi
"$SIM/python.sh" -m pip install --target "$ROOT/.runtime/pylibs" --no-deps \
  gym==0.26.2 gym-notices==0.0.8 rsl-rl-lib==2.2.4 prettytable==3.3.0 pyglet==1.5.31 \
  hydra-core==1.3.2 omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 \
  tensorboard==2.18.0 tensorboard-data-server==0.7.2 absl-py==2.1.0 \
  grpcio==1.68.1 markdown==3.7 werkzeug==3.1.3 GitPython==3.1.44 \
  gitdb==4.0.12 smmap==5.0.2 einops==0.8.0 h5py==3.12.1 protobuf==4.25.5 wcwidth==0.2.13

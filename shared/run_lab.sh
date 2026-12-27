#!/usr/bin/env bash
set -euo pipefail
P2="$(cd "$(dirname "$0")/.." && pwd)"
SIM="${ISAAC_SIM_ROOT:-/opt/isaac-sim-standalone-4.5.0-linux-x86_64}"
RUNTIME="${P2_RUNTIME:-$P2/.runtime}"
LAB="$RUNTIME/IsaacLab"
export PYTHONPATH="$P2/shared:$RUNTIME/pylibs:$LAB/source/isaaclab:$LAB/source/isaaclab_assets:$LAB/source/isaaclab_tasks:$LAB/source/isaaclab_rl:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONUTF8=1
export LANG=C.UTF-8
exec "$SIM/python.sh" "$@"

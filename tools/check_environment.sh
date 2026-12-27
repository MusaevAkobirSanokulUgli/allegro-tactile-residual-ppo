#!/usr/bin/env bash
set -euo pipefail
SIM="${ISAAC_SIM_ROOT:?Set ISAAC_SIM_ROOT to Isaac Sim 4.5}"
ASSETS="${ISAAC_ASSETS:?Set ISAAC_ASSETS to Assets/Isaac/4.5}"
test -x "$SIM/python.sh"
test -f "$ASSETS/Isaac/Robots/Crazyflie/cf2x.usd"
test -f "$ASSETS/Isaac/Robots/Franka/franka_alt_fingers.usd"
test -f "$ASSETS/Isaac/IsaacLab/Robots/Unitree/G1/g1.usd"
command -v ffmpeg
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv

#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
P2="$(dirname "$ROOT")"
mkdir -p "$ROOT/results" "$ROOT/videos" "$ROOT/documentation/images" "$ROOT/isaac_sim/scenes" "$ROOT/.work"
exec bash "$P2/shared/run_lab.sh" "$ROOT/code/src/tactile.py" --mode evaluate --num_envs 1 --episodes 3 --policy residual --checkpoint "$ROOT/models/tactile_residual_ppo.pt" --seed 1412 --record "$@"

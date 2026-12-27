#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
P2="$(dirname "$ROOT")"
# Build and advance the actual scenario, then export the native USD layer.
mkdir -p "$ROOT/results" "$ROOT/isaac_sim/scenes" "$ROOT/documentation/images" "$ROOT/.work"
exec bash "$P2/shared/run_lab.sh" "$ROOT/code/src/tactile.py" --mode evaluate --num_envs 1 --episodes 3 --policy residual --checkpoint "$ROOT/models/tactile_residual_ppo.pt" --seed 1412 "$@"

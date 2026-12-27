"""Obtain NVIDIA pretrained components from the user's installed 4.5 asset pack."""

from pathlib import Path
import os, shutil, hashlib, json

root = Path(__file__).resolve().parents[1]
assets = Path(
    os.environ.get("ISAAC_ASSETS", "/opt/isaacsim_assets/Assets/Isaac/4.5")
)
items = [
    (
        "rl_games/Isaac-Repose-Cube-Allegro-Direct-v0/checkpoint.pth",
        "14_Tactile_Dexterous_Manipulation/models/upstream_allegro.pth",
    ),
    (
        "rsl_rl/Isaac-Velocity-Flat-G1-v0/checkpoint.pt",
        "16_Humanoid_Loco_Manipulation/models/upstream_g1_flat.pt",
    ),
]
rows = []
for source, destination in items:
    # Individual archives only prepare models for projects actually present.
    if not (root / destination.split("/")[0]).is_dir():
        continue
    src = assets / "Isaac/IsaacLab/PretrainedCheckpoints" / source
    dst = root / destination
    if not src.is_file():
        raise SystemExit("Missing NVIDIA asset-pack checkpoint: " + str(src))
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    rows.append(
        {
            "source": str(src),
            "destination": destination,
            "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
            "ownership": "NVIDIA pretrained component, not trained in this portfolio",
        }
    )
print(json.dumps(rows, indent=2))

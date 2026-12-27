"""Relink exported USD text layers to the user's installed NVIDIA asset pack."""

from pathlib import Path
import argparse, re, json

p = argparse.ArgumentParser()
p.add_argument("--asset-root", required=True)
p.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
a = p.parse_args()
root = Path(a.root).resolve()
assets = Path(a.asset_root).resolve()
if not assets.is_dir():
    raise SystemExit("Asset root does not exist")
changed = []
for scene in root.glob("*/isaac_sim/scenes/*.usda"):
    original = scene.read_text(encoding="utf-8")
    text = original
    text = text.replace(
        "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5",
        "/opt/isaacsim_assets/Assets/Isaac/4.5",
    )
    new = text.replace("/opt/isaacsim_assets/Assets/Isaac/4.5", str(assets))
    for old in [
        "/opt/portfolio",
    ]:
        new = new.replace(old, str(root))
    if new != original:
        scene.write_text(new, encoding="utf-8")
        changed.append(str(scene.relative_to(root)))
print(json.dumps({"relinked": changed, "asset_root": str(assets)}, indent=2))

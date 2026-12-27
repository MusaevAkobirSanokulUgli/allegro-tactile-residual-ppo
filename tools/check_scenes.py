"""Read-only composition check for exported native USD scenes (Isaac Python)."""

from pathlib import Path
import json
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
from pxr import Usd, UsdPhysics, UsdGeom, UsdUtils

root = Path(__file__).resolve().parents[1]
rows = []
try:
    for f in sorted(root.glob("*/isaac_sim/scenes/*.usda")):
        stage = Usd.Stage.Open(str(f))
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(f))
        errors = list(unresolved)
        prims = list(stage.Traverse())
        rows.append(
            {
                "scene": str(f.relative_to(root)),
                "prims": len(prims),
                "cameras": sum(x.IsA(UsdGeom.Camera) for x in prims),
                "articulations": sum(
                    x.HasAPI(UsdPhysics.ArticulationRootAPI) for x in prims
                ),
                "unresolved_dependencies": errors,
                "layers": len(layers),
                "non_layer_assets": len(assets),
            }
        )
        print(rows[-1], flush=True)
    (root / "documentation/NATIVE_SCENE_CHECK.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )
    assert rows and all(
        x["prims"] > 5 and not x["unresolved_dependencies"] for x in rows
    )
except BaseException:
    import traceback

    traceback.print_exc()
    raise
finally:
    app.close()

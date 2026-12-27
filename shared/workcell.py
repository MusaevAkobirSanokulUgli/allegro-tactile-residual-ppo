"""Reusable physical Franka workcell. Import only after SimulationApp starts."""

from pathlib import Path
import os, re, numpy as np, cv2
from pxr import UsdGeom, UsdLux, Gf, UsdPhysics, PhysxSchema
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, DynamicCuboid
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.robot.manipulators.examples.franka import Franka
from isaacsim.robot.manipulators.examples.franka.controllers import RMPFlowController
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.sensors.camera import Camera
from vision import look_at
from media import panel, Recorder

ASSETS = Path(
    os.environ.get("ISAAC_ASSETS", "/opt/isaacsim_assets/Assets/Isaac/4.5")
)


class Workcell:
    def __init__(self, root, title, record=False):
        self.root = Path(root)
        self.title = title
        self.world = World(
            stage_units_in_meters=1.0, physics_dt=1 / 120, rendering_dt=1 / 120
        )
        self.stage = self.world.stage
        self.world.scene.add_default_ground_plane()
        light = UsdLux.DomeLight.Define(self.stage, "/World/Light")
        light.CreateIntensityAttr(1100.0)
        self.material = PhysicsMaterial(
            "/World/GripMaterial",
            static_friction=1.5,
            dynamic_friction=1.0,
            restitution=0.0,
        )
        self.box("Table", [0.45, 0, 0.615], [1.35, 1.5, 0.07], [0.18, 0.22, 0.25])
        for x in [-0.15, 1.05]:
            for y in [-0.65, 0.65]:
                self.box(
                    "Leg"
                    + str(x).replace(".", "_").replace("-", "m")
                    + str(y).replace(".", "_").replace("-", "m"),
                    [x, y, 0.3],
                    [0.06, 0.06, 0.6],
                    [0.1, 0.12, 0.14],
                )
        self.robot = self.world.scene.add(
            Franka(
                "/World/Franka",
                name="franka",
                usd_path=str(ASSETS / "Isaac/Robots/Franka/franka_alt_fingers.usd"),
                position=np.array([0, 0, 0.662]),
                gripper_closed_position=np.array([0.012, 0.012]),
            )
        )
        self.robot.set_joints_default_state(
            positions=np.array([0, -0.55, 0, -2.25, 0, 1.75, 0.78, 0.04, 0.04])
        )
        self.robot.gripper.set_action_deltas(None)
        self.camera = Camera("/World/Overview", resolution=(960, 600), frequency=30)
        look_at(self.camera, [1.5, -1.55, 1.6], [0.4, 0, 0.8])
        self.recorder = Recorder(self.root / "videos/demo.mp4", 30) if record else None
        self.count = 0
        self.lines = []
        self.sensor = None

    def box(self, name, pos, scale, color, dynamic=False, mass=0.1):
        name = re.sub("[^A-Za-z0-9_]", "_", name)
        cls = DynamicCuboid if dynamic else FixedCuboid
        kw = {"mass": mass} if dynamic else {}
        obj = self.world.scene.add(
            cls(
                "/World/" + name,
                name=name,
                position=np.array(pos),
                scale=np.array(scale),
                size=1.0,
                color=np.array(color),
                **kw,
            )
        )
        obj.apply_physics_material(self.material)
        return obj

    def start(self):
        self.world.reset()
        self.camera.initialize()
        self.camera.set_clipping_range(0.01, 100.0)
        self.camera.set_focal_length(1.8)
        self.camera.set_horizontal_aperture(2.0955)
        self.controller = RMPFlowController(
            "workcell_rmp", robot_articulation=self.robot, physics_dt=1 / 120
        )
        self.controller.reset()
        for _ in range(30):
            self.world.step(render=True)

    def tick(self, n=1):
        for _ in range(n):
            self.world.step(render=self.count % 4 == 0)
            self.count += 1
            if self.recorder and self.count % 4 == 0:
                rgb = self.camera.get_rgba()
                if rgb.size:
                    self.recorder.write(
                        panel(
                            rgb[:, :, :3],
                            self.sensor,
                            self.title,
                            self.lines,
                            self.world.current_time,
                        )
                    )

    def move(self, pos, orientation=np.array([0.0, 1.0, 0.0, 0.0]), steps=240):
        for _ in range(steps):
            action = self.controller.forward(
                target_end_effector_position=np.asarray(pos),
                target_end_effector_orientation=np.asarray(orientation),
            )
            self.robot.apply_action(action)
            self.tick()
        return float(
            np.linalg.norm(self.robot.end_effector.get_world_pose()[0] - np.array(pos))
        )

    def grip(self, width, steps=90):
        self.robot.gripper.apply_action(
            ArticulationAction(joint_positions=np.array([width, width]))
        )
        self.tick(steps)

    def finish(self):
        self.stage.GetRootLayer().Export(str(self.root / "isaac_sim/scenes/scene.usda"))
        if self.recorder:
            self.recorder.close()
        self.camera.pause()

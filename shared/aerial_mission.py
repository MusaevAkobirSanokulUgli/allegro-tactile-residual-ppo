"""Physical cooperative aerial tracking with rendered RGB-D observations.

The observer and cooperative target both use the trained Crazyflie PPO actor.
Target state is used only for its own controller and independent error audit.
The observer receives a target position only from calibrated rendered RGB-D.
"""

from pathlib import Path
import argparse, json, os, sys

p = argparse.ArgumentParser()
p.add_argument("--root", required=True)
p.add_argument("--seed", type=int, default=1220)
p.add_argument("--episodes", type=int, default=3)
p.add_argument("--seconds", type=float, default=18)
p.add_argument("--record", action="store_true")
p.add_argument("--loss_test", action="store_true")
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
ROOT = Path(args.root)
P2 = ROOT.parent
args.headless = True
args.enable_cameras = True
sys.argv = [sys.argv[0]]
args.experience = (
    os.environ.get(
        "ISAAC_SIM_ROOT",
        "/opt/isaac-sim-standalone-4.5.0-linux-x86_64",
    )
    + "/apps/isaacsim.exp.base.python.kit"
)
app = AppLauncher(args).app
import carb, torch, numpy as np, cv2

ASSETS = os.environ.get("ISAAC_ASSETS", "/opt/isaacsim_assets/Assets/Isaac/4.5")
for k in ["default", "cloud"]:
    carb.settings.get_settings().set("/persistent/isaac/asset_root/" + k, ASSETS)
carb.settings.get_settings().set("/app/asyncRendering", False)
from isaaclab_tasks.direct.quadcopter.quadcopter_env import (
    QuadcopterEnv,
    QuadcopterEnvCfg,
)
from isaaclab.assets import Articulation
from isaaclab.utils.math import subtract_frame_transforms
from isaacsim.sensors.camera import Camera
from pxr import UsdGeom, Gf, UsdPhysics
import omni.usd, omni.replicator.core as rep
from media import Recorder, panel
from vision import look_at, locate, transform, as_numpy

torch.set_num_threads(4)
torch.manual_seed(args.seed)


class Actor(torch.nn.Module):
    def __init__(self, path, device):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(12, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, 4),
        ).to(device)
        d = torch.load(path, map_location=device, weights_only=False)[
            "model_state_dict"
        ]
        self.net.load_state_dict(
            {k[6:]: v for k, v in d.items() if k.startswith("actor.")}
        )
        self.eval()

    def forward(self, x):
        return self.net(x).clamp(-1, 1)


class Mission(QuadcopterEnv):
    def _setup_scene(self):
        super()._setup_scene()
        self.peer = Articulation(
            self.cfg.robot.replace(prim_path="/World/envs/env_.*/Peer")
        )
        self.scene.articulations["peer"] = self.peer
        stage = omni.usd.get_context().get_stage()
        marker = UsdGeom.Cube.Define(stage, "/World/envs/env_0/Peer/body/VisualBeacon")
        marker.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(marker)
        xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.015))
        xf.AddScaleOp().Set(Gf.Vec3f(0.10, 0.10, 0.005))
        marker.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.015, 0.015)])
        observer_marker = UsdGeom.Cube.Define(
            stage, "/World/envs/env_0/Robot/body/ObserverBeacon"
        )
        observer_marker.CreateSizeAttr(1.0)
        ox = UsdGeom.Xformable(observer_marker)
        ox.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.015))
        ox.AddScaleOp().Set(Gf.Vec3f(0.04, 0.04, 0.005))
        observer_marker.CreateDisplayColorAttr([Gf.Vec3f(0.015, 0.08, 0.9)])

    def _apply_action(self):
        super()._apply_action()
        if hasattr(self, "peer_force"):
            self.peer.set_external_force_and_torque(
                self.peer_force,
                self.peer_torque,
                body_ids=self.peer.find_bodies("body")[0],
            )

    def _get_dones(self):
        # No automatic resets inside an observed mission. Failures remain in the log.
        return torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        ), torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)


def camera(path, res=(640, 480)):
    c = Camera(path, resolution=res, frequency=10)
    c.initialize()
    c.set_focal_length(12)
    c.set_horizontal_aperture(20.955)
    c.set_clipping_range(0.02, 100)
    return c


def run():
    cfg = QuadcopterEnvCfg()
    cfg.seed = args.seed
    cfg.scene.num_envs = 1
    cfg.debug_vis = False
    cfg.sim.render_interval = 5
    cfg.episode_length_s = 120
    cfg.robot.spawn.usd_path = ASSETS + "/Isaac/Robots/Crazyflie/cf2x.usd"
    env = Mission(cfg)
    env.reset()
    env.peer_force = torch.zeros(1, 1, 3, device=env.device)
    env.peer_torque = torch.zeros_like(env.peer_force)
    actor = Actor(P2 / "12_Aerial_Visual_Tracking/models/flight_ppo.pt", env.device)
    overview = camera("/World/Overview", (960, 600))
    overview.set_focal_length(18)
    look_at(overview, [1.8, -2.2, 1.65], [0, 0, 1.0])
    cam = camera("/World/ObserverRGBD", (640, 480))
    depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    depth.attach([cam.get_render_product_path()])
    records = []
    video = (
        Recorder(ROOT / "videos" / f"tracking_seed{args.seed}.mp4", 10)
        if args.record
        else None
    )
    for ep in range(args.episodes):
        env.reset()
        env.episode_length_buf[:] = 0
        for robot, pos in [(env._robot, [0, 0, 1.4]), (env.peer, [0, 0, 0.5])]:
            state = robot.data.default_root_state.clone()
            state[:, :3] = torch.tensor(pos, device=env.device)
            state[:, 3:7] = torch.tensor([1, 0, 0, 0], device=env.device)
            state[:, 7:] = 0
            robot.write_root_pose_to_sim(state[:, :7])
            robot.write_root_velocity_to_sim(state[:, 7:])
            robot.reset()
        env._desired_pos_w[:] = torch.tensor([0, 0, 1.4], device=env.device)
        estimate = None
        last_seen = -100.0
        held = None
        trace = []
        last_sensor = None
        for i in range(int(args.seconds / 0.02)):
            t = i * 0.02
            peer_goal = torch.tensor(
                [[0.32 * np.sin(0.24 * t + ep * 0.15), 0.26 * np.sin(0.19 * t), 0.5]],
                device=env.device,
                dtype=torch.float32,
            )
            desired, _ = subtract_frame_transforms(
                env.peer.data.root_pos_w, env.peer.data.root_quat_w, peer_goal
            )
            po = torch.cat(
                [
                    env.peer.data.root_lin_vel_b,
                    env.peer.data.root_ang_vel_b,
                    env.peer.data.projected_gravity_b,
                    desired,
                ],
                -1,
            )
            with torch.inference_mode():
                pa = actor(po)
            env.peer_force.zero_()
            env.peer_force[:, 0, 2] = (
                cfg.thrust_to_weight * env._robot_weight * (pa[:, 0] + 1) / 2
            )
            env.peer_torque[:, 0, :] = cfg.moment_scale * pa[:, 1:]
            if t - last_seen > 0.4:
                if held is None:
                    held = env._robot.data.root_pos_w.clone()
                env._desired_pos_w[:] = held
            obs = env._get_observations()["policy"]
            with torch.inference_mode():
                a = actor(obs)
            env.step(a)
            if i % 5 == 0:
                drone = env._robot.data.root_pos_w[0].cpu().numpy()
                look_at(cam, drone + [0, 0, -0.025], drone + [0, 0, -1])
                env.sim.render()
                env.sim.render()
                rgba = cam.get_rgba()
                dd = np.asarray(depth.get_data())
                if rgba.ndim != 3:
                    for _ in range(8):
                        env.sim.render()
                    rgba = cam.get_rgba()
                if rgba.ndim != 3:
                    continue
                rgb = rgba[:, :, :3]
                lost = args.loss_test and 7 < t < 10
                if rgb.size and dd.shape == rgb.shape[:2] and not lost:
                    est, meta, ann = locate(
                        rgb, dd, cam.get_intrinsics_matrix(), transform(cam)
                    )
                else:
                    est = None
                    meta = {
                        "valid": False,
                        "reason": "injected_camera_dropout"
                        if lost
                        else "no_sensor_frame",
                    }
                    ann = rgb
                if est is not None:
                    estimate = est
                    last_seen = t
                    held = None
                    env._desired_pos_w[:] = torch.tensor(
                        est + [0, 0, 0.9], device=env.device
                    )
                peer = env.peer.data.root_pos_w[0].cpu().numpy()
                err = float(np.linalg.norm(drone[:2] - peer[:2]))
                sep = float(np.linalg.norm(drone - peer))
                trace.append(
                    {
                        "t": t,
                        "drone": drone.tolist(),
                        "peer": peer.tolist(),
                        "visual_valid": meta["valid"],
                        "visual_error_m": float(
                            np.linalg.norm(est - (peer + [0, 0, 0.0175]))
                        )
                        if est is not None
                        else None,
                        "horizontal_error_m": err,
                        "separation_m": sep,
                        "mode": "VISUAL_FOLLOW"
                        if t - last_seen <= 0.4
                        else "HOLD_LOST_TARGET",
                        "sensor": meta,
                    }
                )
                if video:
                    overview_rgb = overview.get_rgba()[:, :, :3].copy()
                    # Measured-pose labels are visualization only, never a perception input.
                    T_view = transform(overview)
                    K_view = as_numpy(overview.get_intrinsics_matrix())
                    for pos, label, color in [
                        (drone, "OBSERVER", (30, 180, 255)),
                        (peer, "COOPERATIVE PEER", (255, 80, 80)),
                    ]:
                        q = (np.asarray(pos) - T_view[:3, 3]) @ T_view[:3, :3]
                        if q[2] > 0:
                            uv = K_view @ q
                            uv = (uv[:2] / uv[2]).astype(int)
                            if 0 <= uv[0] < 960 and 0 <= uv[1] < 600:
                                cv2.circle(overview_rgb, tuple(uv), 12, color, 1)
                                cv2.putText(
                                    overview_rgb,
                                    label,
                                    tuple(uv + [16, -10]),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    color,
                                    1,
                                )
                    frame = panel(
                        overview_rgb,
                        ann,
                        (
                            "18 / COOPERATIVE ASSISTANCE DEMO"
                            if ROOT.name.startswith("18_")
                            else "12 / COOPERATIVE AERIAL VISUAL TRACKING"
                        ),
                        [
                            f"Episode {ep + 1}",
                            trace[-1]["mode"],
                            f"RGB-D: {meta['valid']}",
                            f"Lateral error: {err:.3f} m",
                            f"Separation: {sep:.3f} m",
                            "Actor: trained PPO",
                            "Target: cooperative Crazyflie",
                            "No physical attachment",
                        ],
                        t,
                    )
                    video.write(frame)
                    if i == int(args.seconds / 0.02) - 5:
                        cv2.imwrite(
                            str(
                                ROOT
                                / (
                                    "documentation/images/assistance.png"
                                    if ROOT.name.startswith("18_")
                                    else "documentation/images/demo.png"
                                )
                            ),
                            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                        )
        steady = [r for r in trace if r["t"] > 3 and r["mode"] == "VISUAL_FOLLOW"]
        v = [r["visual_error_m"] for r in steady if r["visual_error_m"] is not None]
        records.append(
            {
                "episode": ep,
                "trace": trace,
                "visual_available_fraction": sum(r["visual_valid"] for r in trace)
                / len(trace),
                "mean_horizontal_error_m": float(
                    np.mean([r["horizontal_error_m"] for r in steady])
                )
                if steady
                else None,
                "minimum_separation_m": min(r["separation_m"] for r in trace),
                "mean_visual_error_m": float(np.mean(v)) if v else None,
                "success": bool(
                    steady
                    and np.mean([r["horizontal_error_m"] for r in steady]) < 0.25
                    and min(r["separation_m"] for r in trace) > 0.45
                ),
                "dropout_injected": args.loss_test,
            }
        )
    if video:
        video.close()
    (ROOT / "results" / f"tracking_seed{args.seed}.json").write_text(
        json.dumps(
            {
                "episodes": records,
                "source": "rendered RGB-D for observer target; peer state for independent audit only",
                "camera_intrinsics": cam.get_intrinsics_matrix().tolist(),
                "calibration": "known virtual stabilized camera extrinsics; not an estimated real camera calibration",
            },
            indent=2,
        )
        + "\n"
    )
    omni.usd.get_context().get_stage().GetRootLayer().Export(
        str(
            ROOT
            / (
                "isaac_sim/scenes/scene_assistance.usda"
                if ROOT.name.startswith("18_")
                else "isaac_sim/scenes/scene.usda"
            )
        )
    )
    cam.pause()
    overview.pause()
    env.close()


try:
    run()
except BaseException:
    import traceback

    traceback.print_exc()
    raise
finally:
    (ROOT / "results/exit_status.json").write_text(
        json.dumps({"exit_code": 1 if sys.exc_info()[0] else 0})
    )
    app.close()

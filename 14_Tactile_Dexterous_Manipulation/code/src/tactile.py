"""Allegro contact-feedback residual PPO over the official pretrained actor.

Force vectors are simulated fingertip contact measurements, not optical tactile
images. Cube starts in hand at reset; this task learns reorientation, not pickup.
"""

from pathlib import Path
import argparse, os, sys, json, time

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["train", "evaluate", "probe"], default="probe")
p.add_argument("--num_envs", type=int, default=128)
p.add_argument("--iterations", type=int, default=300)
p.add_argument("--seed", type=int, default=1410)
p.add_argument("--checkpoint", default="")
p.add_argument("--policy", choices=["base", "residual"], default="base")
p.add_argument("--force_zero", action="store_true")
p.add_argument("--gain", type=float, default=0.10)
p.add_argument("--disturb", action="store_true")
p.add_argument("--episodes", type=int, default=2)
p.add_argument("--record", action="store_true")
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
sys.argv = [sys.argv[0]]
args.headless = True
if args.record:
    args.enable_cameras = True
    args.experience = (
        os.environ.get(
            "ISAAC_SIM_ROOT",
            "/opt/isaac-sim-standalone-4.5.0-linux-x86_64",
        )
        + "/apps/isaacsim.exp.base.python.kit"
    )
app = AppLauncher(args).app
import carb, torch, numpy as np

ASSETS = os.environ.get("ISAAC_ASSETS", "/opt/isaacsim_assets/Assets/Isaac/4.5")
for k in ["default", "cloud"]:
    carb.settings.get_settings().set("/persistent/isaac/asset_root/" + k, ASSETS)
from isaaclab_tasks.direct.allegro_hand.allegro_hand_env_cfg import AllegroHandEnvCfg
from isaaclab_tasks.direct.inhand_manipulation.inhand_manipulation_env import (
    InHandManipulationEnv,
    rotation_distance,
)
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils.math import quat_mul, quat_from_angle_axis
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
import omni.usd
from pxr import UsdGeom, Gf

torch.set_num_threads(4)
torch.manual_seed(args.seed)


class BaseActor(torch.nn.Module):
    def __init__(self, path, device):
        super().__init__()
        d = torch.load(path, map_location=device, weights_only=False)["model"]
        layers = []
        for a, b in [(124, 1024), (1024, 512), (512, 256), (256, 128)]:
            layers += [torch.nn.Linear(a, b), torch.nn.ELU()]
        layers += [torch.nn.Linear(128, 16)]
        self.net = torch.nn.Sequential(*layers).to(device)
        w = {}
        for i in [0, 2, 4, 6]:
            for suffix in ["weight", "bias"]:
                w[f"{i}.{suffix}"] = d[f"a2c_network.actor_mlp.{i}.{suffix}"]
        for suffix in ["weight", "bias"]:
            w[f"8.{suffix}"] = d[f"a2c_network.mu.{suffix}"]
        self.net.load_state_dict(w)
        self.register_buffer("mean", d["running_mean_std.running_mean"].float())
        self.register_buffer("var", d["running_mean_std.running_var"].float())
        self.requires_grad_(False)
        self.eval()

    def forward(self, x):
        return self.net(
            ((x - self.mean) / torch.sqrt(self.var + 1e-5)).clamp(-5, 5)
        ).clamp(-1, 1)


class TactileHand(InHandManipulationEnv):
    def __init__(self, cfg, **kw):
        self.contact = None
        self.base_actor = None
        super().__init__(cfg, **kw)
        self.base_actor = BaseActor(ROOT / "models/upstream_allegro.pth", self.device)
        self.hold = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.best_hold = self.hold.clone()
        self.peak_force = torch.zeros(self.num_envs, device=self.device)

    def _setup_scene(self):
        super()._setup_scene()
        if self.cfg.scene.num_envs == 1:
            # Visualize the existing fixed articulation anchor without changing contacts.
            stage = omni.usd.get_context().get_stage()
            for name, radius, height, z in [
                ("MountColumn", 0.025, 0.47, 0.235),
                ("MountFlange", 0.05, 0.03, 0.485),
                ("MountFoot", 0.09, 0.025, 0.0125),
            ]:
                mount = UsdGeom.Cylinder.Define(stage, "/World/" + name)
                mount.CreateRadiusAttr(radius)
                mount.CreateHeightAttr(height)
                mount.CreateAxisAttr("Z")
                UsdGeom.Xformable(mount).AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
                mount.CreateDisplayColorAttr([Gf.Vec3f(0.18, 0.23, 0.26)])
                mount.GetPrim().SetCustomDataByKey(
                    "role",
                    "visual representation of the fixed hand anchor; no added collision surface",
                )
        self.contact = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/envs/env_.*/Robot/.*_link_3",
                history_length=1,
                update_period=0.0,
            )
        )
        self.scene.sensors["fingertip_contact"] = self.contact

    def force(self):
        return self.contact.data.net_forces_w

    def _get_observations(self):
        o = super()._get_observations()
        f = self.force()
        if args.force_zero:
            f = torch.zeros_like(f)
        o["policy"] = torch.cat(
            [o["policy"], (f / 5).clamp(-5, 5).reshape(self.num_envs, -1)], dim=-1
        )
        return o

    def _pre_physics_step(self, actions):
        self._compute_intermediate_values()
        with torch.no_grad():
            base = self.base_actor(self.compute_full_observations())
        residual = (
            actions.clamp(-1, 1) * args.gain
            if args.policy == "residual"
            else torch.zeros_like(actions)
        )
        super()._pre_physics_step((base + residual).clamp(-1, 1))
        if args.disturb:
            force = torch.zeros(self.num_envs, 1, 3, device=self.device)
            torque = torch.zeros_like(force)
            t = self.episode_length_buf * self.step_dt
            force[:, 0, 0] = ((t > 2) & (t < 2.3)).float() * 0.05
            self.object.set_external_force_and_torque(force, torque)

    def _get_rewards(self):
        angle = rotation_distance(self.object_rot, self.goal_rot)
        dist = torch.linalg.norm(self.object_pos - self.in_hand_pos, dim=-1)
        contact = self.force().norm(dim=-1).amax(dim=-1)
        within = (angle < 0.25) & (dist < 0.12)
        self.hold = torch.where(within, self.hold + 1, 0)
        self.best_hold = torch.maximum(self.best_hold, self.hold)
        self.peak_force = torch.maximum(self.peak_force, contact)
        reward = (
            2 * torch.exp(-3 * angle)
            - 4 * dist
            - 0.002 * self.object_angvel.square().sum(-1)
            - 0.01 * (contact - 8).clamp_min(0)
        )
        self.extras["log"] = {
            "angle_rad": angle.mean(),
            "hold_fraction": (self.best_hold >= 15).float().mean(),
            "contact_N": contact.mean(),
        }
        return reward

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.hand._ALL_INDICES
        super()._reset_idx(env_ids)
        # A bounded in-hand yaw adjustment; initial object pose is independently reset.
        a = torch.empty(len(env_ids), device=self.device).uniform_(0.45, 0.75)
        axis = torch.zeros(len(env_ids), 3, device=self.device)
        axis[:, 2] = 1
        self.goal_rot[env_ids] = quat_mul(
            quat_from_angle_axis(a, axis), self.object_rot[env_ids]
        )
        self.goal_markers.visualize(
            self.goal_pos + self.scene.env_origins, self.goal_rot
        )
        if hasattr(self, "hold"):
            self.hold[env_ids] = 0
            self.best_hold[env_ids] = 0
            self.peak_force[env_ids] = 0


def run():
    c = AllegroHandEnvCfg()
    c.seed = args.seed
    c.scene.num_envs = args.num_envs
    c.sim.device = args.device
    c.observation_space = 136
    c.robot_cfg.spawn.activate_contact_sensors = True
    c.robot_cfg.spawn.usd_path = (
        ASSETS + "/Isaac/Robots/AllegroHand/allegro_hand_instanceable.usd"
    )
    if args.record:
        c.sim.use_fabric = True
        c.robot_cfg.spawn.usd_path = (
            ASSETS + "/Isaac/Robots/AllegroHand/allegro_hand.usd"
        )
    cube = ASSETS + "/Isaac/Props/Blocks/DexCube/dex_cube_instanceable.usd"
    c.object_cfg.spawn.usd_path = cube
    c.goal_object_cfg.markers["goal"].usd_path = cube
    c.episode_length_s = 8
    c.reset_position_noise = 0.005
    c.reset_dof_pos_noise = 0.1
    c.viewer.eye = (0.8, -1.1, 0.9)
    c.viewer.lookat = (0, -0.17, 0.55)
    env = TactileHand(c, render_mode="rgb_array" if args.record else None)
    w = RslRlVecEnvWrapper(env)
    cfg = {
        "num_steps_per_env": 24,
        "save_interval": 100,
        "empirical_normalization": True,
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 0.2,
            "actor_hidden_dims": [256, 128],
            "critic_hidden_dims": [256, 128],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.001,
            "num_learning_epochs": 4,
            "num_mini_batches": 4,
            "learning_rate": 1e-4,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
        "logger": "tensorboard",
        "seed": args.seed,
    }
    runner = OnPolicyRunner(
        w, cfg, log_dir=str(ROOT / ".work/training"), device=args.device
    )
    with torch.no_grad():
        runner.alg.actor_critic.actor[-1].weight.zero_()
        runner.alg.actor_critic.actor[-1].bias.zero_()
    if args.checkpoint:
        runner.load(args.checkpoint)
    if args.mode == "train":
        t = time.time()
        runner.learn(
            num_learning_iterations=args.iterations, init_at_random_ep_len=True
        )
        runner.save(str(ROOT / "models/tactile_residual_ppo.pt"))
        (ROOT / "results/training.json").write_text(
            json.dumps(
                {
                    "iterations": args.iterations,
                    "num_envs": args.num_envs,
                    "seed": args.seed,
                    "transitions": 24 * args.num_envs * args.iterations,
                    "seconds": time.time() - t,
                    "base_actor": "frozen NVIDIA pretrained 124-input actor",
                    "trained_module": "136-input contact-aware residual PPO; action gain 0.10",
                    "config": cfg,
                },
                indent=2,
            )
            + "\n"
        )
    else:
        records = []
        sensor_trace = []
        video = None
        if args.record:
            from isaacsim.sensors.camera import Camera
            from vision import look_at
            from media import Recorder, panel
            import cv2

            cam = Camera("/World/TactileOverview", resolution=(960, 600), frequency=10)
            cam.initialize()
            cam.set_clipping_range(0.01, 100.0)
            look_at(cam, [0.25, -0.45, 1.05], [0, -0.15, 0.55])
            cam.set_focal_length(2.5)
            cam.set_horizontal_aperture(2.0955)
            video = Recorder(ROOT / "videos" / f"tactile_{args.policy}.mp4", 10)
        policy = runner.get_inference_policy(device=args.device)
        for ep in range(args.episodes):
            obs, _ = w.reset()
            env.episode_length_buf[:] = 0
            alive = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
            best = torch.zeros(env.num_envs, device=env.device)
            peak = torch.zeros_like(best)
            last = torch.zeros_like(best)
            for i in range(210 if args.mode == "evaluate" else 3):
                with torch.inference_mode():
                    act = (
                        policy(obs)
                        if args.policy == "residual"
                        else torch.zeros(env.num_envs, 16, device=env.device)
                    )
                obs, rew, done, info = w.step(act)
                alive &= ~done.bool()
                best = torch.maximum(best, torch.where(alive, env.best_hold, 0))
                peak = torch.maximum(peak, torch.where(alive, env.peak_force, 0))
                last = torch.where(
                    alive, rotation_distance(env.object_rot, env.goal_rot), last
                )
                if args.record and i % 3 == 0:
                    env.sim.render()
                    rgba = cam.get_rgba()
                    if rgba.ndim != 3:
                        for _ in range(8):
                            env.sim.render()
                        rgba = cam.get_rgba()
                    force = env.force()[0].norm(dim=-1).cpu().numpy()
                    speed = float(env.object.data.root_lin_vel_w[0].norm())
                    angle = float(rotation_distance(env.object_rot, env.goal_rot)[0])
                    sensor_trace.append(
                        {
                            "t": ep * 7 + i / 30,
                            "contact_N": force.tolist(),
                            "object_speed_m_s": speed,
                            "angle_rad": angle,
                            "alive": bool(alive[0]),
                        }
                    )
                    sensor = np.zeros((300, 440, 3), dtype=np.uint8)
                    for k, value in enumerate(force):
                        cv2.rectangle(
                            sensor,
                            (30 + k * 100, 270 - min(220, int(value * 20))),
                            (80 + k * 100, 270),
                            (60, 200, 230),
                            -1,
                        )
                        cv2.putText(
                            sensor,
                            f"{value:.1f}N",
                            (20 + k * 100, 295),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (230, 230, 230),
                            1,
                        )
                    if rgba.ndim == 3:
                        frame = panel(
                            rgba[:, :, :3],
                            sensor,
                            "14 / TACTILE IN-HAND REORIENTATION",
                            [
                                f"Policy: {args.policy}",
                                f"Episode: {ep + 1}",
                                f"Angle error: {angle:.3f} rad",
                                f"Contact max: {force.max():.2f} N",
                                f"Object speed: {speed:.3f} m/s",
                                f"Goal held: {int(best[0])} frames",
                                f"Alive: {bool(alive[0])}",
                                "Ghost cube: orientation target",
                            ],
                            ep * 7 + i / 30,
                        )
                        video.write(frame)
                        if ep == 0 and i == 120:
                            cv2.imwrite(
                                str(ROOT / "documentation/images/demo.png"),
                                cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                            )
            for j in range(env.num_envs):
                records.append(
                    {
                        "episode": ep,
                        "env": j,
                        "survived": bool(alive[j]),
                        "held_goal_frames": int(best[j]),
                        "final_angle_rad": float(last[j]),
                        "peak_fingertip_contact_N": float(peak[j]),
                        "success": bool(alive[j] and best[j] >= 15),
                    }
                )
        if video:
            video.close()
            cam.pause()
            (ROOT / "results/tactile_sensor_trace.json").write_text(
                json.dumps(sensor_trace, indent=2) + "\n"
            )
        label = (
            args.policy
            + ("_force_zero" if args.force_zero else "")
            + ("_disturbed" if args.disturb else "")
        )
        (ROOT / "results" / f"{args.mode}_{label}_seed{args.seed}.json").write_text(
            json.dumps(
                {
                    "trials": records,
                    "sensor_bodies": env.contact.body_names,
                    "seed": args.seed,
                    "success_definition": "survive 7s and hold orientation within 0.25rad for >=0.5s at least once",
                },
                indent=2,
            )
            + "\n"
        )
        if args.num_envs == 1:
            omni.usd.get_context().get_stage().GetRootLayer().Export(
                str(ROOT / "isaac_sim/scenes/scene.usda")
            )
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

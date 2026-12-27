# Tactile Residual PPO for In-Hand Manipulation

An Allegro Hand rotates a cube in its palm to a target orientation. A residual PPO policy adds fingertip contact forces on top of a frozen pretrained controller, and an ablation checks whether touch actually helps.

[![Demo](media/demo.gif)](https://cdn.jsdelivr.net/gh/MusaevAkobirSanokulUgli/allegro-tactile-residual-ppo@main/14_Tactile_Dexterous_Manipulation/videos/tactile_residual.mp4)

**[Watch the full video](https://cdn.jsdelivr.net/gh/MusaevAkobirSanokulUgli/allegro-tactile-residual-ppo@main/14_Tactile_Dexterous_Manipulation/videos/tactile_residual.mp4)**

![Isaac Sim](https://img.shields.io/badge/Isaac_Sim-4.5-76B900) ![Python](https://img.shields.io/badge/Python-3-3776AB) ![Validation](https://img.shields.io/badge/validation-simulation-555)

## The problem

Adding a sensor to a policy does not prove the policy uses it. This is a controlled experiment: the base controller, the tactile residual, and the same residual with its force input zeroed, all under one success criterion.

## How it works

```mermaid
flowchart LR
    S0["Joint and object state"] --> S1
    S1["Frozen base policy"] --> S2
    S2["Fingertip forces (4 × 3D)"] --> S3
    S3["Residual PPO"] --> S4
    S4["Bounded action sum"] --> S5
    S5["Contact physics"]
```

## Engineering highlights

- **Residual learning.** A 136-input actor (256–128 ELU) corrects a frozen 124-input NVIDIA policy, with its authority capped at 0.10.
- **Contact sensing.** Twelve normalized force components come from PhysX contacts at four fingertips.
- **Ablation by design.** Zeroing the force channel isolates the contribution of touch.
- **Training.** 128 environments, 300 iterations, 921,600 transitions.

## Results

| Metric | Result |
|---|---|
| Base policy | 122 / 128 |
| Tactile residual | 119 / 128 |
| Residual, forces zeroed | 124 / 128 |
| Base, with disturbance | 120 / 128 |
| Tactile residual, with disturbance | 122 / 128 |

**Finding:** the tactile residual did not outperform the base policy, and removing the force input did not hurt it. The differences are small, so this setup gives no evidence of a tactile benefit. I report it as a negative result because that is what the experiment showed.

All figures come from the logs in the `results` folder.

## Scope and limitations

The base policy is an NVIDIA pretrained checkpoint and was not trained here. Episodes start with the cube already in the palm. Contact forces are simulated and are not an optical tactile or slip sensor. Success means holding the cube for 7 s and staying within 0.25 rad of the goal for at least 0.5 s.

## Running it

Requires Ubuntu 22.04, an NVIDIA RTX GPU, Isaac Sim 4.5 standalone, the matching NVIDIA 4.5 asset pack and FFmpeg. Isaac Lab 2.0.2 is fetched and pinned by the setup script. Developed on an RTX A6000.

```bash
export ISAAC_SIM_ROOT=/path/to/isaac-sim-standalone-4.5.0-linux-x86_64
export ISAAC_ASSETS=/path/to/Assets/Isaac/4.5

bash tools/check_environment.sh
bash tools/setup_runtime.sh
python3 tools/prepare_models.py
python3 tools/relocate_scenes.py --asset-root "$ISAAC_ASSETS"

cd 14_Tactile_Dexterous_Manipulation
bash RUN_DEMO.sh      # recorded demo
bash EVALUATE.sh      # evaluation run
bash TRAIN_PIPELINE.sh  # retrain the residual
```

Runs overwrite the files in `results/` and `videos/`, so work on a copy if you want to keep the published evidence.

## Repository guide

| Path | Contents |
|---|---|
| `14_Tactile_Dexterous_Manipulation/code/src/tactile.py` | Environment, residual policy, rewards, ablation |
| `14_Tactile_Dexterous_Manipulation/models/` | Trained residual weights |
| `14_Tactile_Dexterous_Manipulation/results/` | Every evaluation, including the ablation |

## Third-party components

NVIDIA robot assets are not redistributed; they load from your own Isaac Sim asset pack. The base checkpoint is copied from that pack by `tools/prepare_models.py`.

## Author

**Akobir Musaev**, Physical AI and robotics developer. [More projects on GitHub](https://github.com/MusaevAkobirSanokulUgli)

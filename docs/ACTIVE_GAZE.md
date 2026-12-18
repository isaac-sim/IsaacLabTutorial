# Active gaze

`IsaacTutorial-Place-Vial-SO101-ActiveGaze` sees the scene through a fixed, foveated scene camera from Isaac Lab's
`isaaclab_fovi` package. Its retina samples densely where it looks and sparsely in the periphery, and the policy
moves the gaze while it moves the arm.

The task needs the `fovi` extra, which installs `isaaclab_fovi` from the tutorial's Isaac Lab release and the
policy libraries:

```bash
uv sync --locked --extra fovi
```

## Goals and actors

The goal and the actor are independent presets, and any goal combines with any actor:

| Preset | Goal |
| --- | --- |
| `numbered` (default) | The opening with the vial's number |
| `nearest` | Any opening, as in the state task |

| Preset | Actor |
| --- | --- |
| (default) | Frozen foveated DINOv3 on the 128×128 retina, read out with proprioception and gaze |
| `cnn` | CNN trained from scratch on the 64×64 retina, with proprioception and gaze |

The actor preset changes what the actor is and what it reads, not the task: the scene, the scene camera, the
rewards and the resets are the same. The critic sees the privileged state, including the target opening, with
either goal and either actor.

The default actor's cost is set by how many DINO layers it runs. It exits after the first 6, which keeps
pretrained features at a fraction of the cost and trained to a higher success rate than 2 layers or all of them.
`env.observations.vision.tokens.params.num_layers=N` exits after the first `N` layers instead, and
`num_layers=null` runs them all. Both actors run in BF16 mixed precision, and the DINO tokens are kept in BF16.
The encoder runs through `torch.compile`, which costs about a minute at start-up;
`env.observations.vision.tokens.params.compiled=false` turns that off.

The default actor downloads its encoder from Hugging Face on first use:
[`fovi-pytorch/fovi-dinov3-splus_omni-warped-cartesian_res-128_in1k`](https://huggingface.co/fovi-pytorch/fovi-dinov3-splus_omni-warped-cartesian_res-128_in1k),
at a pinned commit, under the DINOv3 License in that repository.

## Gaze

- The camera is an ideal square pinhole; the retina spans its field of view, so the gaze can reach anything the
  camera sees.
- The gaze is `isaaclab_fovi`'s: `GazeAction` moves it in software, turning the retina within the fixed camera's
  image, `gaze_state` observes it, and `gaze_teacher_labels` supervises it.
- Two of the eight actions move the gaze (tilt, pan). An action of 1 moves an angle by 0.1 field radii, a field
  radius being half the retina's field of view, and the gaze stays within 1 field radius of the optical axis.
  The actor observes the gaze and its velocity in the same units.
- The teacher looks at a point in the world that the task picks: the vial until the grasp, then the goal. The PPO
  loss adds the teacher's gaze actions as labels (`agent.algorithm.oracle_weight`, 1.0);
  `presets=no_gaze_supervision` turns this off.
- Episodes start the gaze at random, on the vial or the goal, or a few degrees off either
  (`env.actions.gaze.mixed_resets`).

## Train

The task trains with its own script, because action chunking wraps the environment and the reset curriculum
needs its own runner:

```bash
uv run --extra fovi python -m isaaclab_tutorial.active_gaze.train train --output runs/numbered presets=numbered,newton_warp
```

Several GPUs train with one process on each, every process with its own `--num_envs` environments, and the
gradients are averaged at each optimizer step:

```bash
uv run --extra fovi --extra optix python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 --module isaaclab_tutorial.active_gaze.train train --num_envs 8192 --iterations 2500 --output runs/numbered presets=numbered,newton_optix,chunking agent.algorithm.micro_batch_size=4096
```

On four 48 GB GPUs that run reached 99.9% success in playback from the home pose; the same run on one GPU
reached 90%.

Every argument that is not a script option is an Isaac Lab configuration override, as with `isaaclab train`.
Useful presets and overrides:

- `newton_warp` renders with Newton; the default is OVRTX path-traced RGB (`--extra ovrtx`). The faster
  OVRTX Minimal modes (`minimal_full_mdl`, `minimal_diffuse_mdl`, with `_shadows` variants) draw no background.
  `newton_optix` (`--extra optix`) traces Newton's scene in hardware on an RTX GPU with a recent driver: several
  times faster than `newton_warp`, with the same image but for a few edge pixels. In training it places every
  environment at the origin, because its shadows speckle when thousands of environments are spread out; `play`
  and `inspect` lay them out 0.9 m apart again, where a few hundred stay nearly clean.
- `sim2real` adds the tutorial's physical randomization, scene colours, a camera mount that moves each episode,
  and photometric variation of the retina. Without it the scene camera sits at one place for every goal and
  actor. The gaze stays relative to the moved mount, and its teacher aims from it (`mount="tracked"`). The
  default actor also learns to predict the mount's move.
- `chunking` makes each policy decision a plan of three control steps. The retina is rendered and encoded once per
  decision, so a control step costs about a third as much; rendering and DINO are nearly all of a step's cost.
- `cnn` and `num_layers`, described above, choose the actor and its cost.
- `agent.algorithm.micro_batch_size=N` bounds the update's memory. A minibatch (`--minibatches`, 4 by default) is
  one optimizer step; its gradient is accumulated over microbatches of at most `N` samples, so a smaller `N`
  saves memory without changing the step. `--measure_memory` records a run's peak GPU memory in `memory.json`.
- `env.scene.eye.cmf_a_deg=…` changes how strongly the retina is foveated; a large value makes it nearly uniform.

Each run writes `run.json` next to its checkpoints. It records the overrides, the retina, the gaze and the control
rates. `--checkpoint path/model_N.pt` resumes a run with its saved overrides, which include its `--num_envs`,
`--minibatches`, `--save_interval` and `--seed`. A new override or flag replaces the saved value, and
`presets=…,finetune` warm-starts at a lower learning rate. Add `--logger wandb` for W&B.

## Play and inspect

```bash
uv run --extra fovi python -m isaaclab_tutorial.active_gaze.train play --checkpoint runs/numbered/model_4999.pt --diagnostics --output runs/numbered_play
uv run --extra fovi python -m isaaclab_tutorial.active_gaze.train inspect --num_envs 4 --output runs/inspect presets=numbered,newton_warp
```

`play` builds the run's saved configuration, without the training run's environment count, minibatches, save
interval and seed; a `presets=` argument would replace the saved preset list. Both write videos and frames of the
retina. `inspect` always shows a dense camera next to it, and `play` does with `--diagnostics`; without it `play`
renders the retina alone, which is cheaper when many environments are played for statistics. The dense camera sits
on the scene camera's mount and moves with it under `sim2real`. `inspect` sweeps the gaze through every reset
category without a policy, and checks that resetting one environment leaves the others alone.

## Deploy

The default DINO policy runs on the real robot through a LEAPP bundle. The bundle samples the real camera's
images on the simulator's retinal grid, so describe that camera as a `fovi.sensing.projection.CameraModel` in
JSON: `model` (`pinhole` or `fisheye`), `image_size` (height, width), `intrinsics` (fx, fy, cx, cy) and OpenCV
`distortion` coefficients.

```bash
uv run --extra fovi --extra leapp python -m isaaclab_tutorial.active_gaze.deployment.export --checkpoint runs/numbered/model_4999.pt --camera_model camera.json --output bundles/numbered
uv run --extra fovi --extra leapp --with "lerobot[feetech]==0.6.1" python -m isaaclab_tutorial.active_gaze.deployment.run --bundle bundles/numbered --joint-map joint_map.json --port /dev/ttyACM0
```

`run` drives the arm through LeRobot, the version the tutorial's own robot scripts use. It stays read-only unless `--execute` is given with a verified joint map and a start pose, as described in
[SIM2REAL.md](SIM2REAL.md). Without `--camera_model`, the export uses the simulated camera; such a bundle can be
checked in simulation with `train.py play --deployment_bundle`, but `run` refuses to execute it. That check
compares the bundle with the simulator's own encoder one image at a time, so it needs
`env.observations.vision.tokens.params.batch_size=1` and `env.observations.vision.tokens.params.compiled=false`.

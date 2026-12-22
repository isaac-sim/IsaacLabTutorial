# Demo media

The Isaac Lab Project Developers created and provide these SO-101 simulation
clips under [Apache-2.0](../LICENSE), the same license as this repository.
Both clips are rendered entirely in simulation. No third-party footage is
included, and no audio is used.

## MP4

[demo.mp4](demo.mp4) uses H.264/AVC encoding (libx264).

## GIF

[demo.gif](demo.gif) is a GIF animation of the same simulation recording.

## Assets in both clips

- TheRobotStudio SO-101 follower and its camera mount.
- Workshop mat (`mat.usda`, used for the recording).
- Workshop rack and its referenced rack geometry.
- Workshop vial and its opaque geometry.

Underlying assets retain their applicable licenses; see the
[asset notices](../ASSET_NOTICES.md) and
[workshop asset license](../src/isaaclab_tutorial/assets/workshop/LICENSE).

## Record in Isaac Lab

Use a distilled camera-policy checkpoint to record the SO-101 task:

```bash
uv run --extra video isaaclab play --task IsaacTutorial-Place-Vial-SO101-Camera --rl_library rsl_rl --num_envs 1 --checkpoint /path/to/distilled/model.pt --visualizer newton --video --video_length 273 presets=newton_mjwarp,newton_renderer
```

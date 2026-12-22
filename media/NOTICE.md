# Demo media

The Isaac Lab Project Developers provide these SO-101 simulation clips under
[Apache-2.0](../LICENSE), the same license as this repository. No audio is used.

## MP4

[demo.mp4](demo.mp4) uses H.264/AVC encoding (libx264).

## GIF

[demo.gif](demo.gif) is a GIF animation of the same simulation recording.

## Record in Isaac Lab

Use a distilled camera-policy checkpoint to record the SO-101 task:

```bash
uv run --extra video isaaclab play --task IsaacTutorial-Place-Vial-SO101-Camera --rl_library rsl_rl --num_envs 1 --checkpoint /path/to/distilled/model.pt --visualizer newton --video --video_length 273 presets=newton_mjwarp,newton_renderer
```

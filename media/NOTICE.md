# Demo media

The following clips were created and are provided by the Isaac Lab Project
Developers. Both are distributed under [Apache-2.0](../LICENSE), the same license
as this repository. They contain rendered simulation footage, with no third-party
video footage and no audio.

## MP4

- **File:** [demo.mp4](demo.mp4).
- **Creation:** rendered playback of the distilled wrist-camera policy for the
  SO-101 vial-placement task, starting from the canonical home/reset pose.
- **Format:** H.264/AVC encoded with libx264, 960 × 540, 30 fps, approximately
  9.1 seconds. There is no audio stream.
- **Assets:** the SO-101 follower and its camera mount; the workshop mat
  (`mat.usda`), rack (`rack.usda` and `Vial_rack_simple.usda`), and vial
  (`vial.usda` and `Vial_opaque.usda`) from the
  [recording revision](https://github.com/isaac-sim/IsaacLabTutorial/tree/064ae4e5a691f771ada1e4b985bc30c6d3672ad2/src/isaaclab_tutorial/assets/workshop).
  The mat was replaced by the desk after this recording; the labeled-vial
  variant was also added later. The workshop assets carry the
  [Apache-2.0 workshop license at that revision](https://github.com/isaac-sim/IsaacLabTutorial/blob/064ae4e5a691f771ada1e4b985bc30c6d3672ad2/src/isaaclab_tutorial/assets/workshop/LICENSE).
  The SO-101 asset license is listed in [ASSET_NOTICES.md](../ASSET_NOTICES.md).
  The scene camera, lights, and background are configured by the tutorial and
  simulator. MicroDuck geometry is not used in this clip.
- **Materials:** the recording revision's
  [OmniPBR shader](https://github.com/isaac-sim/IsaacLabTutorial/blob/064ae4e5a691f771ada1e4b985bc30c6d3672ad2/src/isaaclab_tutorial/assets/workshop/OmniPBR.mdl)
  carries `Copyright (c) 2022-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.`
  and BSD-3-Clause terms. That source-code notice is separate from the rendered
  clip's Apache-2.0 license.
- **Public redistribution:** the developers provide this rendered clip under
  Apache-2.0. The robot and workshop asset notices remain applicable to the
  underlying assets; the clip does not relicense them.

## GIF

- **File:** [demo.gif](demo.gif).
- **Creation:** an animated GIF version of the same SO-101 simulation recording.
- **Format:** 960 × 540, approximately 9.12 seconds; the GIF frame timing is
  approximately 12.5 fps. No audio is used.
- **Assets and attribution:** the same SO-101 robot, camera mount, mat, rack,
  and vial assets listed for the MP4. No additional footage or audio is included.
- **Public redistribution:** provided by the Isaac Lab Project Developers under
  [Apache-2.0](../LICENSE), the same as the repository.

## Reproduction commands

[Commit 064ae4e](https://github.com/isaac-sim/IsaacLabTutorial/commit/064ae4e5a691f771ada1e4b985bc30c6d3672ad2)
records the re-recording of both files from the distilled wrist-camera policy,
including the canonical start, scene, duration, and resolution. It does not
record the exact checkpoint identifier or original shell commands. The commands
below document an equivalent recording/conversion workflow; they are not a
claim of byte-for-byte reproduction of the checked-in files.

On a supported training machine, substitute the distilled camera-policy
checkpoint and record an episode from the external scene view:

```bash
uv run --extra video isaaclab play --task IsaacTutorial-Place-Vial-SO101-Camera --rl_library rsl_rl --num_envs 1 --checkpoint /path/to/distilled/model.pt --visualizer newton --video --video_length 273 presets=newton_mjwarp,newton_renderer
```

Use the recorded MP4 under the run's `videos/play/` directory as the input below.
These conversion commands require an FFmpeg executable on `PATH`; see the
[video dependency notes](../docs/INSTALLATION_DEPENDENCIES.md#video-recording).

```bash
ffmpeg -y -i /path/to/recorded.mp4 -t 9.1 -vf scale=960:540 -r 30 -c:v libx264 -pix_fmt yuv420p -an media/demo.mp4
ffmpeg -y -i media/demo.mp4 -filter_complex "fps=12.5,scale=960:540:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" -an -loop 0 media/demo.gif
```

FFmpeg and its codec libraries retain their own licenses. The Apache-2.0 grant
above applies to the supplied media files.

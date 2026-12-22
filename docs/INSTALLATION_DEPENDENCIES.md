# Installation dependencies

This describes the dependency selection in the checked-in `uv.lock` and
`pyproject.toml` for Python 3.12. The default installation is `uv sync --locked`,
without an optional extra. uv also installs the development group by default;
excluding that group does not change the six packages below.

## Default installation

| Package | Locked version | Why users receive it | Platform selection |
| --- | --- | --- | --- |
| `llvmlite` | 0.49.0 | `isaaclab` → `numba` → `llvmlite` | Default on supported Linux and Windows platforms |
| `matplotlib` | 3.11.1 | Direct dependency of `isaaclab`; also used by `open3d` | Default on supported Linux and Windows platforms |
| `qpsolvers` | 4.13.0 | `isaaclab` → `pin-pink` → `qpsolvers` | Default on Linux; the `pin-pink` dependency is excluded on Windows |
| `regex` | 2026.9.3 | `isaaclab` → `transformers` → `regex` | Default on supported Linux and Windows platforms |
| `tqdm` | 4.70.0 | Direct dependency of `isaaclab`; also reached through Transformers and other packages | Default on supported Linux and Windows platforms |
| `certifi` | 2026.11.20 | `isaaclab` → `requests` → `certifi`; also reached through Hugging Face/HTTPX | Default on supported Linux and Windows platforms |

None of these six packages requires a tutorial optional extra on Linux.
The platform markers include Linux x86-64 and aarch64 and Windows AMD64.
Being present in the lockfile alone is not evidence that an optional dependency
is installed: the selection above was checked against the default requirement
export and compared with exports using `--extra video` and `--extra leapp`.

## SO-101 hardware and export

The [SO-101 workflow](SIM2REAL.md) uses two separate environments:

- **Training/export machine:** the default project environment uses PyTorch
  2.11.0 from the CUDA 13 index and Torchvision 0.26.0. Exporting a deployment
  bundle adds `--extra leapp`, which installs LEAPP 0.7.2 and its dependencies.
  LEAPP is not selected by the default project install.
- **Linux robot computer:** `uv run --script` on `calibrate.py`,
  `inspect_so101.py`, `home_so101.py`, or `deploy.py` creates an isolated script
  environment. Their inline metadata requests `lerobot[feetech]==0.6.1`,
  `torch==2.10.0`, and `torchvision==0.25.0`. Both PyTorch packages are explicitly
  sourced from `https://download.pytorch.org/whl/cpu`. `deploy.py` also requests
  LEAPP 0.7.2. These are separate from the project's CUDA environment and do
  not require installing Isaac Lab on the robot computer.

LeRobot's `feetech` extra adds the servo SDK, serial, and configuration-comparison
requirements. Its base dependencies include OpenCV Headless. The selected
`feetech` workflow does not request LeRobot's dataset/training, `av-dep`, or
TorchCodec extras. The inline scripts pin the top-level versions above, but do
not have a checked-in transitive lockfile: downstream package versions and any
codec libraries carried by the selected OpenCV wheel can vary. Retain those
packages' own notices rather than treating them as project code.

The `ffplay` camera-preview command in SIM2REAL.md requires a separately
installed system FFmpeg distribution that includes `ffplay`. The Python hardware
scripts do not install that executable. Its version and codec configuration are
chosen by the user and can be inspected with `ffplay -version`.

## Video recording

The documented `uv run --extra video ...` workflow selects:

```text
isaaclab-tutorial[video] → isaaclab[video] → moviepy 1.0.3
                                           ├── imageio 2.38.1
                                           └── imageio-ffmpeg 0.6.0
```

MoviePy and imageio-ffmpeg are absent from the default requirement export. Users
install them when they select the video extra. The repository does not contain
an FFmpeg executable; the selected imageio-ffmpeg wheel supplies one at install
time. MoviePy uses it as a subprocess. `IMAGEIO_FFMPEG_EXE` or MoviePy configuration
can select a different executable, whose build and terms must then be checked
separately.

The locked imageio-ffmpeg 0.6.0 wheels were inspected for the supported platforms:

| Wheel platform | Bundled FFmpeg executable | Build/license |
| --- | --- | --- |
| Linux x86-64 | 7.0.2-static, John Van Sickle build | `--enable-gpl --enable-version3 --enable-static`; GPL-3.0-or-later |
| Linux aarch64 | 7.0.2-static, John Van Sickle build | `--enable-gpl --enable-version3 --enable-static`; GPL-3.0-or-later |
| Windows AMD64 | 7.1 | `--enable-gpl --enable-version3 --enable-static`; GPL-3.0-or-later |

The Python wrapper is BSD-2-Clause; that does not replace the executable's GPL
terms. Confirmed external codec libraries common to these builds include:

- H.264/AVC: `libx264`; H.265/HEVC: `libx265`.
- VP8/VP9: `libvpx`; AV1: `libaom`; MPEG-4 Part 2: `libxvid`;
  Theora: `libtheora`; JPEG 2000: `libopenjpeg`.
- Audio: `libmp3lame`, `libopus`, `libvorbis`, `libspeex`,
  `libopencore-amrnb`, `libopencore-amrwb`, and `libvo-amrwbenc`.

This lists confirmed external codec libraries, not every native codec supported
by FFmpeg. The Linux builds also enable `libdav1d` for AV1 decoding. The Linux
wheels disable `ffplay`, so their recorder executable does not replace the system
camera-preview dependency above.

Isaac Lab's recorder writes video using `codec="libx264", audio=False`.
The checked-in `media/demo.mp4` contains H.264/AVC video and no audio stream;
`media/demo.gif` uses GIF animation and no audio. Their production and
redistribution notices are in [media/NOTICE.md](../media/NOTICE.md).

The FFmpeg executable bundled with imageio-ffmpeg is not normally placed on
`PATH`. To locate it after installing the video extra:

```bash
uv run --extra video python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
```

## Evidence

- Dependency versions and platform/extra selection: [uv.lock](../uv.lock) and
  [pyproject.toml](../pyproject.toml).
- Hardware environment pins: the inline metadata in
  [deploy.py](../src/isaaclab_tutorial/utils/deploy.py),
  [calibrate.py](../src/isaaclab_tutorial/utils/calibrate.py),
  [inspect_so101.py](../src/isaaclab_tutorial/utils/inspect_so101.py), and
  [home_so101.py](../src/isaaclab_tutorial/utils/home_so101.py).
- LeRobot optional-dependency selection: [0.6.1 package metadata](https://pypi.org/pypi/lerobot/0.6.1/json).
- FFmpeg binaries: the imageio-ffmpeg 0.6.0 Linux x86-64, Linux aarch64, and Windows
  wheels whose URLs and hashes are recorded in uv.lock; their embedded build
  configuration includes the GPL and version-3 flags listed above.
- Recorder settings: [the pinned Isaac Lab recorder](https://github.com/isaac-sim/IsaacLab/blob/49b8bd0715940d31901730a0337a0e0adeb172f6/source/isaaclab/isaaclab/envs/utils/video_recorder.py).

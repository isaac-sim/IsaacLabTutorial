# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline checks of real-robot preprocessing and feedback command semantics."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from isaaclab_tutorial.utils.deploy import JOINTS, JointMap, VisualPolicy, main, require_start_pose


def mapping():
    return JointMap(
        {
            "units": "lerobot_degrees_and_gripper_percent",
            "verified": False,
            "joints": {name: {"scale": -0.02, "offset": 0.1, "limits": [-1, 1]} for name in JOINTS},
        }
    )


def policy(shoulder_scale=0.033):
    runtime = SimpleNamespace()

    def infer(inputs):
        runtime.inputs = inputs
        return {"policy/action": torch.tensor([[2.0, -2.0, 0.5, 0.0, 0.0, 0.0]])}

    runtime.run_policy = infer
    return VisualPolicy(
        runtime,
        {
            "joint_order": list(JOINTS),
            "joint_units": "radians",
            "policy_hz": 30,
            "relative_target_hz": 120,
            "proprioception": ["joint_pos", "joint_vel", "joint_target", "previous_clipped_action"],
            "history_order": "oldest_first_repeat_initial_frame",
            "history_length": 2,
            "image_shape": [1, 6, 48, 64],
            "image_preprocessing": "RGB_uint8_divided_by_255",
            "action_scale": [0.033, shoulder_scale, 0.033, 0.033, 0.033, 0.02],
        },
        mapping(),
    )


@pytest.mark.parametrize("shoulder_scale", [0.033, 0.04])
def test_image_history_proprioception_and_feedback_targets(shoulder_scale):
    pytest.importorskip("cv2")
    p = policy(shoulder_scale)
    q = np.zeros(6)
    p.infer(np.full((480, 640, 3), 255, np.uint8), q, q, q)
    torch.testing.assert_close(p.runtime.inputs["policy/wrist_rgb"], torch.ones(1, 6, 48, 64))
    np.testing.assert_allclose(p.target(q), [0.033, -shoulder_scale, 0.0165, 0, 0, 0])
    np.testing.assert_allclose(p.target(q + 0.1), [0.133, 0.1 - shoulder_scale, 0.1165, 0.1, 0.1, 0.1])
    p.infer(np.zeros((480, 640, 3), np.uint8), q, q + 20, q + 0.2)
    image = p.runtime.inputs["policy/wrist_rgb"]
    assert image[:, :3].eq(1).all() and image[:, 3:].eq(0).all()
    obs = p.runtime.inputs["policy/proprioception"]
    torch.testing.assert_close(obs[0, 6:12], torch.full((6,), 12.0))
    torch.testing.assert_close(obs[0, 12:18], torch.full((6,), 0.2))
    torch.testing.assert_close(obs[0, 18:], torch.tensor([1.0, -1.0, 0.5, 0.0, 0.0, 0.0]))


def test_joint_mapping_roundtrip_negative_direction_and_limits():
    m = mapping()
    native = dict.fromkeys(JOINTS, 4.0)
    commands = m.commands(m.positions(native))
    np.testing.assert_allclose(list(commands.values()), [4] * 6)
    clipped = m.commands(np.full(6, 2.0))
    np.testing.assert_allclose(m.positions({name: clipped[f"{name}.pos"] for name in JOINTS}), [1] * 6)
    with pytest.raises(ValueError, match="finite"):
        m.commands(np.full(6, np.nan))


def test_rejects_wrong_camera_shape_and_nonfinite_actor_output():
    pytest.importorskip("cv2")
    p = policy()
    q = np.zeros(6)
    with pytest.raises(ValueError, match="aspect ratio"):
        p.infer(np.zeros((480, 1280, 3), np.uint8), q, q, q)
    p.runtime.run_policy = lambda inputs: {"policy/action": torch.full((1, 6), float("nan"))}
    with pytest.raises(ValueError, match="invalid actions"):
        p.infer(np.zeros((48, 64, 3), np.uint8), q, q, q)


def test_execution_rejects_pose_outside_common_travel_before_clipping():
    m = mapping()
    m.require_in_limits(np.zeros(6))
    measured = np.zeros(6)
    measured[2] = 1.2
    with pytest.raises(ValueError, match="elbow_flex"):
        m.require_in_limits(measured)
    with pytest.raises(ValueError, match="Measured pose"):
        m.require_in_limits(np.full(6, np.nan))


def test_start_pose_rejects_wrong_home_and_invalid_reference():
    reference = {"position": [0.1] * 6, "tolerance_rad": 0.035}
    require_start_pose(np.full(6, 0.12), reference)
    with pytest.raises(ValueError, match="home pose"):
        require_start_pose(np.zeros(6), reference)
    with pytest.raises(ValueError, match="home pose"):
        require_start_pose(np.full(6, np.nan), reference)
    with pytest.raises(ValueError, match="reference"):
        require_start_pose(np.zeros(6), {"position": [0] * 5, "tolerance_rad": 0.1})


@pytest.mark.parametrize("hold", [False, True])
def test_diagnostic_stop_holds_measured_raw_position_only_when_requested(hold):
    from unittest.mock import Mock

    from isaaclab_tutorial.utils.deploy import finish_motor_control

    robot = SimpleNamespace(bus=Mock())
    position = {name: 2048 for name in JOINTS}
    robot.bus.sync_read.return_value = position
    finish_motor_control(robot, hold=hold)
    if hold:
        robot.bus.sync_read.assert_called_once_with("Present_Position", normalize=False)
        robot.bus.sync_write.assert_called_once_with("Goal_Position", position, normalize=False)
    else:
        robot.bus.sync_read.assert_not_called()
        robot.bus.sync_write.assert_not_called()
    robot.bus.disconnect.assert_called_once_with(disable_torque=not hold)


@pytest.mark.parametrize("operation", ["sync_read", "sync_write"])
def test_diagnostic_hold_failure_releases_torque(operation):
    from unittest.mock import Mock

    from isaaclab_tutorial.utils.deploy import finish_motor_control

    robot = SimpleNamespace(bus=Mock())
    getattr(robot.bus, operation).side_effect = RuntimeError("Bus failed")
    with pytest.raises(RuntimeError, match="Bus failed"):
        finish_motor_control(robot, hold=True)
    robot.bus.disconnect.assert_called_once_with(disable_torque=True)


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("missing", "requires --joint-map-sha256"),
        ("changed", "does not match"),
        ("unverified", "physically verified"),
        ("matching", "requires --start-pose"),
    ],
)
def test_execute_checks_the_recorded_joint_map_before_connecting(tmp_path, monkeypatch, capsys, case, error):
    data = json.loads((Path(__file__).parents[1] / "config/so101_joint_map.example.json").read_text())
    data.update(verified=case != "unverified", calibration_sha256="a" * 64)
    path = tmp_path / "map.json"
    path.write_text(json.dumps(data))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if case == "changed":
        data["joints"]["shoulder_pan"]["offset"] += 0.1
        path.write_text(json.dumps(data))

    argv = ["deploy.py", "--bundle", "bundle.yaml", "--port", "unused", "--joint-map", str(path), "--execute"]
    if case != "missing":
        argv.extend(["--joint-map-sha256", digest])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def test_execute_rechecks_pose_after_warmup(tmp_path, monkeypatch):
    from unittest.mock import Mock, call

    from isaaclab_tutorial.utils import deploy

    robot = Mock()
    robot.calibration = {name: SimpleNamespace(range_min=0, range_max=4095) for name in JOINTS}
    robot.calibration_fpath.read_bytes.return_value = b"calibration"
    native = dict.fromkeys(JOINTS, 5.0)
    robot.bus.sync_read.side_effect = lambda register: native.copy()
    policy_stub = Mock()
    policy_stub.infer.side_effect = lambda *args: native.update(shoulder_pan=10.0)
    monkeypatch.setattr(deploy, "VisualPolicy", lambda *args: policy_stub)
    monkeypatch.setattr(deploy, "LatestCamera", Mock())
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setitem(sys.modules, "leapp", SimpleNamespace(InferenceManager=Mock()))
    monkeypatch.setitem(
        sys.modules,
        "lerobot.robots.so_follower",
        SimpleNamespace(SO101Follower=lambda cfg: robot, SO101FollowerConfig=Mock()),
    )
    data = {
        "units": "lerobot_degrees_and_gripper_percent",
        "verified": True,
        "joints": {name: {"scale": -0.02, "offset": 0.1, "limits": [-1, 1]} for name in JOINTS},
        "calibration_sha256": hashlib.sha256(b"calibration").hexdigest(),
    }
    path = tmp_path / "map.json"
    path.write_text(json.dumps(data))
    start = tmp_path / "start.json"
    start.write_text(json.dumps({"position": [0.0] * 6, "tolerance_rad": 0.035}))
    (tmp_path / "contract.json").write_text("{}")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "deploy.py",
            "--bundle",
            str(tmp_path / "bundle.yaml"),
            "--port",
            "unused",
            "--joint-map",
            str(path),
            "--joint-map-sha256",
            hashlib.sha256(path.read_bytes()).hexdigest(),
            "--start-pose",
            str(start),
            "--execute",
        ],
    )
    with pytest.raises(ValueError, match="home pose"):
        main()
    assert robot.bus.method_calls[-3:] == [
        call.disable_torque(),
        call.sync_read("Present_Position"),
        call.disconnect(disable_torque=True),
    ]
    robot.bus.sync_write.assert_not_called()
    robot.configure.assert_not_called()


def test_configure_seeds_the_fresh_validated_position():
    from unittest.mock import Mock, call

    from isaaclab_tutorial.utils.deploy import configure_from_current_pose

    robot = Mock()
    native = dict.fromkeys(JOINTS, 4.0)
    robot.bus.sync_read.return_value = native
    measured = configure_from_current_pose(robot, mapping(), {"position": [0.0] * 6, "tolerance_rad": 0.035})
    np.testing.assert_allclose(measured, [0.02] * 6)
    assert robot.mock_calls == [
        call.bus.disable_torque(),
        call.bus.sync_read("Present_Position"),
        call.bus.sync_write("Goal_Position", native),
        call.configure(),
    ]


def test_slow_goal_write_does_not_enable_torque(monkeypatch):
    from unittest.mock import Mock

    from isaaclab_tutorial.utils import deploy

    robot = Mock()
    robot.bus.sync_read.return_value = dict.fromkeys(JOINTS, 5.0)
    monkeypatch.setattr(deploy, "time", SimpleNamespace(monotonic=Mock(side_effect=[0.0, 0.2])))
    with pytest.raises(RuntimeError, match="refusing to enable torque"):
        deploy.configure_from_current_pose(robot, mapping(), {"position": [0.0] * 6, "tolerance_rad": 0.035})
    robot.configure.assert_not_called()

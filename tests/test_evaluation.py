# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for exact batched rollout accounting."""

import json
from types import SimpleNamespace

import pytest
import torch

from isaaclab_rl import rsl_rl

from isaaclab_tutorial.assets import RESET_DATASET_SHA256
from isaaclab_tutorial.utils import evaluation
from isaaclab_tutorial.utils.evaluation import _install_episode_counter


class _TerminationManager:
    def __init__(self, terms):
        self.terms = terms

    def get_term(self, name):
        return self.terms[name]


class _FakeWrapper:
    """Two environments; world zero finishes twice before world one finishes once."""

    def __init__(self):
        self.num_envs = 2
        self.unwrapped = self
        self._so101_reset_dataset_sha256 = RESET_DATASET_SHA256
        self._so101_reset_grasped = torch.zeros(2, dtype=torch.bool)
        self._so101_reset_lifted = torch.zeros(2, dtype=torch.bool)
        self._so101_reset_vial_pose = torch.tensor([0.23, -0.04, 0.05, 0, 0, 0, 1.0]).repeat(2, 1)
        self._so101_reset_rack_pose = torch.tensor([0.18, 0.08, 0.04, 0, 0, 0, 1.0]).repeat(2, 1)
        self.cfg = SimpleNamespace(
            scene=SimpleNamespace(robot=SimpleNamespace(init_state=SimpleNamespace(pos=(0, 0, 0))))
        )
        self.termination_manager = _TerminationManager(
            {
                "success": torch.tensor([True, False]),
                "vial_dropped": torch.tensor([False, True]),
                "vial_out_of_bounds": torch.tensor([False, False]),
                "time_out": torch.tensor([False, False]),
            }
        )
        self._so101_terminal_progress = torch.tensor([[True, True, True, False], [True, False, False, True]])
        self._so101_terminal_max_rack_force = torch.tensor([2.0, 30.0])
        self._so101_terminal_max_support_force = torch.tensor([3.0, 8.0])
        self._so101_terminal_support_contact_time = torch.tensor([0.1, 2.0])
        self._so101_terminal_time_to_success_s = torch.tensor([8.5, 0.0])
        self.steps = iter((torch.tensor([True, False]), torch.tensor([True, False]), torch.tensor([True, True])))

    def step(self, actions):
        return None, None, next(self.steps), {}


def test_install_episode_counter_uses_the_acceptance_contract(monkeypatch):
    monkeypatch.setattr(evaluation, "_install_episode_counter", lambda target: target)
    assert evaluation.install_episode_counter() == evaluation.EVALUATION_EPISODES
    assert evaluation.DEFAULT_EVALUATION_EPISODES == 1024


def test_episode_counter_counts_each_world_once_and_reports_outcomes(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(rsl_rl, "RslRlVecEnvWrapper", _FakeWrapper)
    monkeypatch.setattr(evaluation, "EXACT_EVALUATION_ACTIVE", False)
    output = tmp_path / "audit.json"
    monkeypatch.setenv("SO101_EVALUATION_OUTPUT", str(output))
    monkeypatch.setattr(evaluation.sys, "argv", ["play", "--checkpoint", "source.pt"])
    _install_episode_counter(target=2)
    monkeypatch.setattr(evaluation.sys, "argv", ["play", "presets=physx"])
    assert evaluation.EXACT_EVALUATION_ACTIVE is True
    wrapper = _FakeWrapper()
    wrapper.cfg = SimpleNamespace(
        scene=wrapper.cfg.scene,
        episode_length_s=30.0,
        is_finite_horizon=False,
        observations=SimpleNamespace(
            wrist_rgb=SimpleNamespace(
                enable_corruption=True,
                image=SimpleNamespace(params={"focal_scale_range": (0.95, 1.05), "sensor_cfg": object()}),
            )
        ),
        events=SimpleNamespace(
            vial_mass=SimpleNamespace(params={"mass_distribution_params": (0.012, 0.030), "asset_cfg": object()})
        ),
    )
    actions = torch.zeros((2, 6))

    wrapper.step(actions)
    wrapper.step(actions)  # world zero finishing again must not be counted
    with pytest.raises(SystemExit) as exit_info:
        wrapper.step(actions)

    assert exit_info.value.code == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("SO101_EVAL_RESULT="))
    result = json.loads(line.removeprefix("SO101_EVAL_RESULT="))
    assert result["episodes"] == 2
    assert result["successes"] == 1
    assert result["success_rate"] == pytest.approx(0.5)
    assert result["grasp_rate"] == pytest.approx(1.0)
    assert result["lift_rate"] == pytest.approx(0.5)
    assert result["insertion_rate"] == pytest.approx(0.5)
    assert result["vial_lost_rate"] == pytest.approx(0.5)
    assert result["unsafe_rack_contact_rate"] == pytest.approx(0.5)
    assert result["mean_peak_rack_contact_force_n"] == pytest.approx(16.0)
    assert result["max_rack_contact_force_n"] == pytest.approx(30.0)
    assert result["mean_peak_jaw_support_force_n"] == pytest.approx(5.5)
    assert result["mean_jaw_support_contact_time_s"] == pytest.approx(1.05)
    assert result["jaw_support_over_1s_rate"] == pytest.approx(0.5)
    assert result["mean_time_to_success_s"] == pytest.approx(8.5)
    saved = json.loads(output.read_text())
    assert saved["summary"] == result
    assert saved["runtime"]["reset_dataset_sha256"] == RESET_DATASET_SHA256
    assert saved["argv"] == ["--checkpoint", "source.pt"]
    assert saved["runtime"]["episode_length_s"] == 30.0
    assert saved["runtime"]["observation_corruption"] == {"wrist_rgb": True}
    assert saved["runtime"]["observation_parameters"]["wrist_rgb"]["image"] == {"focal_scale_range": [0.95, 1.05]}
    assert saved["runtime"]["event_parameters"]["vial_mass"] == {"mass_distribution_params": [0.012, 0.030]}
    assert [episode["env_id"] for episode in saved["episodes"]] == [0, 1]
    assert [episode["success"] for episode in saved["episodes"]] == [True, False]


def test_episode_counter_rejects_a_mismatched_batch(monkeypatch):
    monkeypatch.setattr(rsl_rl, "RslRlVecEnvWrapper", _FakeWrapper)
    _install_episode_counter(target=1)

    with pytest.raises(RuntimeError, match="--num_envs 1"):
        _FakeWrapper().step(torch.zeros((2, 6)))


def test_episode_counter_requires_a_positive_target():
    with pytest.raises(ValueError):
        _install_episode_counter(target=0)


@pytest.mark.parametrize("case", ["custom", "grasped", "lifted", "seated"])
def test_audit_rejects_untrusted_or_started_episodes_before_stepping(monkeypatch, case):
    monkeypatch.setattr(rsl_rl, "RslRlVecEnvWrapper", _FakeWrapper)
    monkeypatch.setattr(evaluation, "EXACT_EVALUATION_ACTIVE", False)
    _install_episode_counter(target=2)
    wrapper = _FakeWrapper()
    if case == "custom":
        wrapper._so101_reset_dataset_sha256 = "0" * 64
    elif case == "seated":
        wrapper._so101_reset_vial_pose[1, :3] = torch.tensor([0.18, 0.08, 0.07])
    else:
        getattr(wrapper, f"_so101_reset_{case}")[1] = True
    with pytest.raises(RuntimeError, match="acceptance audit"):
        wrapper.step(torch.zeros((2, 6)))
    assert next(wrapper.steps).tolist() == [True, False]

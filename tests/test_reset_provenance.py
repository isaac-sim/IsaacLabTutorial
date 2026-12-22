# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reset events require the digest to come from outside the state archive."""

import hashlib
from types import SimpleNamespace

import pytest

from isaaclab.managers import EventTermCfg

from isaaclab_tutorial.assets import RESET_DATASET
from isaaclab_tutorial.tasks.place_vial.mdp.events import ResetFromDataset
from isaaclab_tutorial.tasks.place_vial.reset.curriculum import ALL_PHASES
from isaaclab_tutorial.tasks.place_vial.reset.dataset import load_reset_dataset, save_reset_dataset


def test_training_requires_independently_approved_reset_data(tmp_path):
    states = load_reset_dataset(RESET_DATASET)["states"]
    states["vial_pose"][0, 0] += 0.001
    path = tmp_path / "custom.pt"
    # Save with a matching internal checksum, as the generator does.
    save_reset_dataset(path, states, generator={}, validation={})
    env = SimpleNamespace(num_envs=1, device="cpu", cfg=SimpleNamespace(seed=42))
    params = {"dataset_path": str(path), "phase_weights": ALL_PHASES}
    cfg = EventTermCfg(func=ResetFromDataset, mode="reset", params=params)
    with pytest.raises(ValueError, match="SHA-256"):
        ResetFromDataset(cfg, env)
    cfg.params["dataset_sha256"] = None
    with pytest.raises(ValueError, match="SHA-256"):
        ResetFromDataset(cfg, env)

    cfg.params["dataset_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    ResetFromDataset(cfg, env)
    assert env._so101_reset_dataset_sha256 == cfg.params["dataset_sha256"]


def test_reject_precredited_home_rows_even_with_an_explicit_digest(tmp_path):
    states = load_reset_dataset(RESET_DATASET)["states"]
    states["grasped"][states["phase"] == 0] = True
    path = tmp_path / "precredited.pt"
    save_reset_dataset(path, states, generator={}, validation={})
    env = SimpleNamespace(num_envs=1, device="cpu", cfg=SimpleNamespace(seed=42))
    params = {
        "dataset_path": str(path),
        "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "phase_weights": ALL_PHASES,
    }
    cfg = EventTermCfg(func=ResetFromDataset, mode="reset", params=params)
    with pytest.raises(ValueError, match="Home resets"):
        ResetFromDataset(cfg, env)

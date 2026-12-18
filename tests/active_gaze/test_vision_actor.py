"""The DINO actor: early exit, its inputs, its gradients, and how it composes with the goals."""

from copy import deepcopy

import pytest
import torch
from tensordict import TensorDict


def test_dino_early_exit_keeps_the_pretrained_layers():
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    from isaaclab_tutorial.active_gaze.learning.dino import keep_layers

    def config(layers):
        return DINOv3ViTConfig(
            hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=layers, image_size=32
        )

    torch.manual_seed(0)
    full = DINOv3ViTModel(config(4)).eval()
    short = DINOv3ViTModel(config(2)).eval()
    short.load_state_dict(full.state_dict(), strict=False)
    pixels = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = short(pixel_values=pixels).last_hidden_state
        assert torch.equal(keep_layers(full, 2)(pixel_values=pixels).last_hidden_state, expected)
    with pytest.raises(ValueError, match="num_layers"):
        keep_layers(full, 3)


@pytest.mark.parametrize("goal", ["numbered", "nearest"])
def test_the_actor_composes_with_either_goal_and_changes_only_what_the_actor_reads(goal):
    from isaaclab_tutorial.active_gaze.agents import ActiveGazePPORunnerCfg, CnnPPORunnerCfg
    from isaaclab_tutorial.active_gaze.configuration import compose, describe

    dino, dino_agent, _ = compose([f"presets={goal}", "env.scene.eye.cmf_a_deg=10.0"])
    cnn, cnn_agent, _ = compose([f"presets={goal},cnn", "env.scene.eye.cmf_a_deg=10.0"])
    assert isinstance(dino_agent, ActiveGazePPORunnerCfg) and not isinstance(dino_agent, CnnPPORunnerCfg)
    assert isinstance(cnn_agent, CnnPPORunnerCfg)
    assert (describe(dino, dino_agent)["policy"], describe(cnn, cnn_agent)["policy"]) == ("dino", "cnn")
    assert describe(dino, dino_agent)["goal"] == describe(cnn, cnn_agent)["goal"] == goal
    # The retina's resolution is the only difference in the scene: the camera and its mount are shared.
    assert (dino.scene.eye.foveated_res, cnn.scene.eye.foveated_res) == (128, 64)
    assert dino.scene.eye.replace(foveated_res=64).to_dict() == cnn.scene.eye.to_dict()
    assert dino.scene.eye.cmf_a_deg == 10.0
    assert hasattr(dino.observations.vision, "tokens") and hasattr(cnn.observations.vision, "image")
    for name in ("proprio", "critic", "oracle"):
        assert getattr(dino.observations, name).to_dict() == getattr(cnn.observations, name).to_dict()
    assert list(dino.observations.proprio.to_dict())[-1] == "gaze"
    for name in ("actions", "rewards", "terminations", "events", "curriculum"):
        assert getattr(dino, name).to_dict() == getattr(cnn, name).to_dict()
    assert dino_agent.obs_groups == cnn_agent.obs_groups == {"actor": ["proprio", "vision"], "critic": ["critic"]}
    assert dino_agent.critic.to_dict() == cnn_agent.critic.to_dict()
    assert dino_agent.actor.distribution_cfg.to_dict() == cnn_agent.actor.distribution_cfg.to_dict()
    assert dino_agent.algorithm.to_dict() == cnn_agent.algorithm.to_dict()


def test_readout_reads_bf16_tokens_in_full_and_mixed_precision():
    from isaaclab_tutorial.active_gaze.learning.readout import VisionReadout

    torch.manual_seed(0)
    readout = VisionReadout(16, 8, width=16, heads=2, blocks=1, spatial_channels=2, output_dim=8)
    tokens = torch.randn(3, 8, 16).to(torch.bfloat16)
    full = readout(tokens)
    assert full.dtype == torch.float32
    torch.testing.assert_close(full, readout(tokens.float()))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = readout(tokens)
    assert mixed.dtype == torch.bfloat16
    torch.testing.assert_close(mixed.float(), full, atol=0.05, rtol=0.05)


@pytest.mark.parametrize("gaze_supervision", ["no_gaze_supervision", "grasp_gated"])
def test_actor_uses_vision_excludes_state_and_round_trips(gaze_supervision):
    from isaaclab_tutorial.active_gaze.configuration import compose
    from isaaclab_tutorial.active_gaze.learning.config import VisionActorCfg
    from isaaclab_tutorial.active_gaze.learning.models import VisionActor

    cfg = compose([f"presets={gaze_supervision}"])[1].to_dict()
    assert cfg["algorithm"].get("rnd_cfg") is None
    for key in ("hidden_dims", "readout_dim", "readout_width", "readout_heads", "readout_blocks", "spatial_channels"):
        assert cfg["actor"][key] == getattr(VisionActorCfg(), key)
    actor_cfg = cfg["actor"].copy()
    actor_cfg.pop("class_name")
    obs = TensorDict(
        dict(
            proprio=torch.randn(4, 30),
            vision=torch.randn(4, 8, 16),
            critic=torch.randn(4, 72),
            oracle=torch.randn(4, 3),
        ),
        batch_size=[4],
    )
    actor = VisionActor(obs, cfg["obs_groups"], "actor", 8, **actor_cfg)
    output = actor(obs)
    assert output.shape == (4, 8)
    changed = obs.clone()
    changed["critic"].fill_(float("nan"))
    changed["oracle"].fill_(float("nan"))
    torch.testing.assert_close(actor(changed), output)
    changed["vision"].zero_()
    assert not torch.allclose(actor(changed), output)
    # Moving one token to another grid position changes the action: the readout keeps the tokens' order.
    changed["vision"] = obs["vision"].flip(1)
    assert not torch.allclose(actor(changed), output)
    output.square().sum().backward()
    assert actor.readout.vision_projection.weight.grad.abs().sum() > 0
    assert actor.readout.cls.grad.abs().sum() > 0
    assert actor.mlp[-1].weight.grad[-2:].abs().sum() > 0
    restored = VisionActor(obs, cfg["obs_groups"], "actor", 8, **actor_cfg)
    restored.load_state_dict(deepcopy(actor.state_dict()))
    torch.testing.assert_close(restored(obs), output)
    with pytest.raises(ValueError, match="proprio and vision only"):
        VisionActor(obs, {"actor": ["proprio", "vision", "critic"]}, "actor", 8, **actor_cfg)

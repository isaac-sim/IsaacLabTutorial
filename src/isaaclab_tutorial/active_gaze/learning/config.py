"""Configuration of the actor that reads frozen vision tokens."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg


@configclass
class VisionActorCfg(RslRlMLPModelCfg):
    class_name: str = "isaaclab_tutorial.active_gaze.learning.models:VisionActor"
    hidden_dims: list = [512, 256, 128]
    activation: str = "elu"
    obs_normalization: bool = True
    distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(
        class_name="isaaclab_tutorial.active_gaze.learning.distributions:ClippedGaussianDistribution",
        init_std=0.5,
        std_type="log",
    )
    readout_dim: int = 128
    readout_width: int = 256
    readout_heads: int = 4
    readout_blocks: int = 2
    spatial_channels: int = 4
    extrinsics_head: bool = False
    """Add a head that predicts the camera mount's move from the actor's latent."""

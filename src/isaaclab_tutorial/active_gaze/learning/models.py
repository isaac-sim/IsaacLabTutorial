"""RSL-RL feedforward actor that reads frozen vision tokens through a trainable attention readout."""

import torch
from rsl_rl.models import MLPModel

from .readout import VisionReadout


class VisionActor(MLPModel):
    """Frozen retinal tokens through a trainable readout, then a motor and gaze MLP with proprioception.

    Only proprioception is empirically normalized. Privileged and teacher groups are excluded explicitly. The frozen
    encoder runs in the environment's observation term.
    """

    def __init__(
        self,
        obs,
        obs_groups,
        obs_set,
        output_dim,
        *,
        readout_dim=128,
        readout_width=256,
        readout_heads=4,
        readout_blocks=2,
        spatial_channels=4,
        extrinsics_head=False,
        **kwargs,
    ):
        self.readout_dim = readout_dim
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.readout = VisionReadout(
            obs["vision"].shape[-1],
            obs["vision"].shape[-2],
            width=readout_width,
            heads=readout_heads,
            blocks=readout_blocks,
            spatial_channels=spatial_channels,
            output_dim=readout_dim,
        )
        self.extrinsics_head = None
        self.extrinsics_prediction = None
        if extrinsics_head:
            self.extrinsics_head = torch.nn.Sequential(
                torch.nn.Linear(self._get_latent_dim(), 128), torch.nn.ELU(), torch.nn.Linear(128, 9)
            )
            torch.nn.init.zeros_(self.extrinsics_head[-1].weight)
            torch.nn.init.zeros_(self.extrinsics_head[-1].bias)

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        if set(obs_groups[obs_set]) != {"proprio", "vision"}:
            raise ValueError("Actor inputs must be proprio and vision only.")
        if obs["vision"].ndim != 3:
            raise ValueError("Expected (batch, tokens, channels) vision tokens.")
        return ["proprio"], obs["proprio"].shape[-1]

    def _get_latent_dim(self):
        return self.obs_dim + self.readout_dim

    def get_latent(self, obs, masks=None, hidden_state=None):
        latent = torch.cat((super().get_latent(obs), self.readout(obs["vision"])), dim=-1)
        if self.extrinsics_head is not None:
            self.extrinsics_prediction = self.extrinsics_head(latent)
        return latent

    def as_jit(self):
        raise NotImplementedError(
            "Export the encoder, readout and MLP together with the active-gaze deployment export."
        )

    def as_onnx(self, verbose=False):
        raise NotImplementedError(
            "Export the encoder, readout and MLP together with the active-gaze deployment export."
        )

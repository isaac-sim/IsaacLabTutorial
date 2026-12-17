"""Trainable attention readout of frozen vision tokens: a CLS summary and an ordered spatial readout."""

import torch
from torch import nn
from torch.nn import functional as F


class ReadoutLayer(nn.Module):
    """Pre-normalized attention followed by a residual feedforward layer."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, tokens: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        batch, count, width = tokens.shape
        qkv = self.qkv(self.norm1(tokens)).reshape(batch, count, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        value = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed)
        tokens = tokens + self.projection(value.transpose(1, 2).reshape(batch, count, width))
        return tokens + self.mlp(self.norm2(tokens))


class VisionReadout(nn.Module):
    """Read (batch, tokens, channels) vision tokens out as a CLS summary and their ordered spatial projections.

    CLS attends to every token, and each vision token attends to CLS only, so the tokens exchange information through
    CLS. The vision tokens are projected independently before flattening, which preserves their grid positions. The
    readout is trained in every PPO minibatch; only the frozen encoder's tokens are cached.
    """

    def __init__(
        self,
        vision_dim: int,
        vision_tokens: int,
        width: int = 256,
        heads: int = 4,
        blocks: int = 2,
        spatial_channels: int = 4,
        output_dim: int = 128,
    ):
        super().__init__()
        if min(vision_dim, vision_tokens, width, heads, blocks, spatial_channels, output_dim) <= 0 or width % heads:
            raise ValueError("Readout dimensions must be positive and width divisible by heads.")
        self.vision_projection = nn.Linear(vision_dim, width)
        self.position_embedding = nn.Parameter(torch.empty(vision_tokens, width))
        nn.init.normal_(self.position_embedding)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.blocks = nn.ModuleList(ReadoutLayer(width, heads) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        allowed = torch.ones(1 + vision_tokens, 1 + vision_tokens, dtype=torch.bool)
        allowed[1:, 1:] = False
        self.register_buffer("allowed", allowed)
        self.spatial_projection = nn.Linear(width, spatial_channels)
        self.readout = nn.Sequential(nn.Linear(width + vision_tokens * spatial_channels, output_dim), nn.GELU())

    def forward(self, vision: torch.Tensor) -> torch.Tensor:
        # Mixed precision reads the BF16 tokens as they are; full precision needs them in the weights' type.
        if not torch.is_autocast_enabled(vision.device.type):
            vision = vision.to(self.vision_projection.weight.dtype)
        visual = self.vision_projection(vision) + self.position_embedding
        tokens = torch.cat((self.cls.expand(len(vision), -1, -1), visual), dim=1)
        for block in self.blocks:
            tokens = block(tokens, self.allowed)
        tokens = self.norm(tokens)
        return self.readout(torch.cat((tokens[:, 0], self.spatial_projection(tokens[:, 1:]).flatten(1)), dim=-1))

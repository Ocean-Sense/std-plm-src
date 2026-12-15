"""Decode partition products and encode aligned wind-sea and swell histories."""

import math

import torch
from torch import nn


def decode_partitions(packed, *, physical=False):
    """Decode packed partitions in feature units or in metres and seconds."""
    height, period, bearing = packed.unbind(-1)
    height_known = height >= 0
    wave_present = height_known & (height >= 5)
    period_known = wave_present & (period > 0)
    direction_known = wave_present & (bearing != -32767)
    angle = (bearing.float() + 18000) * (math.pi / 18000)
    height_scale, period_scale = (100, 100) if physical else (400, 1000)
    fields = torch.stack((height.float() / height_scale, period.float() / period_scale,
                          angle.sin(), angle.cos()), -1)
    known = torch.stack((height_known, period_known, direction_known, direction_known), -1)
    return fields.masked_fill(~known, 0), known


class PartitionHistoryEncoder(nn.ModuleList):
    """Embed wind-sea and exchangeable swell histories for the joint forecast."""

    def __init__(self, frames, width):
        super().__init__(nn.Sequential(nn.Linear(7 * frames, width // 2), nn.SiLU()) for _ in range(2))

    def forward(self, values, known):
        history = torch.cat((values, known[..., :3]), dim=-1)
        history = history.permute(0, 2, 3, 4, 1, 5).flatten(-2)
        sea = self[0](history[..., 0, :])
        swell = self[1](history[..., 1:, :]).mean(-2)
        return torch.cat((sea, swell), dim=-1).permute(0, 3, 1, 2)

"""A shared partition-conditioned attention forecast and two alternative postprocessors."""

import importlib.util

import torch
from torch import nn
from torch.nn import functional as F

from model.tide_conditioned_forecast import HistoricalTideForecast
from model.wave_partitions import PartitionHistoryEncoder, decode_partitions


class PartitionedAttention(nn.Module):
    def __init__(self, ocean, normalization, frames, leads):
        super().__init__()
        self.shape = tuple(ocean.shape)
        self.leads = leads
        self.backbone = HistoricalTideForecast(
            ocean, normalization, leads, history_attention_frames=frames, residual_current=True,
            ocean_neighbor_attention=True, local_spacetime_frames=frames)
        self.partitions = PartitionHistoryEncoder(frames, self.backbone.network.input.out_channels)

    def forward(self, history, observed, packed_history):
        context = self.partitions(*decode_partitions(packed_history))
        batch = history.size(0)
        flat = history.transpose(1, 2).flatten(-2)
        heads, _, _ = self.backbone(flat, None, None, observed, history_context=context)
        fields = [heads[name].reshape(batch, *self.shape, self.leads, channels)
                  for name, channels in (("flow", 2), ("wave", 4), ("wind", 2))]
        return torch.cat(fields, dim=-1).permute(0, 3, 4, 1, 2).contiguous()


def corrector_inputs(forecast, latest_partitions, ocean):
    """Provide both correctors with identical forecasts and issue-time sea-state descriptors."""
    fields, known = decode_partitions(latest_partitions)
    energy = fields[..., 0].square()
    total = energy.sum(-1)
    available = known[..., 0].all(-1) & (total > 0)
    fraction = (energy[..., 0] / total.clamp_min(1e-12)).masked_fill(~available, 0)
    bearing = fields[..., 0, 2:] * fraction.unsqueeze(-1)
    descriptors = torch.cat((fraction.unsqueeze(-1), bearing, available.unsqueeze(-1)), -1).movedim(-1, 1)
    repeated = descriptors.unsqueeze(1).expand(-1, forecast.size(1), -1, -1, -1)
    return torch.cat((forecast, repeated), dim=2).masked_fill(~ocean, 0)


class WindResponseCorrector(nn.Module):
    """Route signed wind corrections over earlier forecast leads to wave and current readouts."""

    def __init__(self, ocean, leads, width=48, response_width=16, patch=4, *, current_lead_only=False):
        super().__init__()
        self.patch = patch
        self.response_width = response_width
        self.current_lead_only = current_lead_only
        self.register_buffer("ocean", torch.as_tensor(ocean, dtype=torch.bool), persistent=False)
        self.embed = nn.Conv2d(12, width, patch, stride=patch)
        self.lead = nn.Parameter(torch.zeros(leads, width, 1, 1))
        self.spatial = nn.Sequential(nn.GroupNorm(1, width), nn.Conv2d(width, width, 3, padding=1),
                                     nn.SiLU(), nn.Conv2d(width, width, 3, padding=2, dilation=2))
        self.wind = nn.Conv2d(width, 2 * patch**2, 1)
        self.ocean_residual = nn.Conv2d(width, 6 * patch**2, 1)
        for head in (self.wind, self.ocean_residual):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.query = nn.Conv2d(width, 2 * response_width, 1)
        self.key = nn.Conv2d(width, response_width, 1)
        self.wind_value = nn.Conv2d(2 * patch**2, response_width, 3, padding=1, bias=False)
        self.flow_response = nn.Conv2d(response_width, 2 * patch**2, 1, bias=False)
        self.wave_response = nn.Conv2d(response_width, 4 * patch**2, 1, bias=False)

    def forward(self, forecast, latest_partitions):
        features, padding = self.encode(forecast, latest_partitions)
        return self.correct(forecast, features, padding)

    def encode(self, forecast, latest_partitions):
        batch, leads, _, height, width = forecast.shape
        inputs = corrector_inputs(forecast, latest_partitions, self.ocean)
        padding = (0, -width % self.patch, 0, -height % self.patch)
        features = self.embed(F.pad(inputs.flatten(0, 1), padding))
        features = (features.unflatten(0, (batch, leads)) + self.lead.to(features.dtype)).flatten(0, 1)
        return features + self.spatial(features), padding

    def correct(self, forecast, features, padding):
        batch, leads, _, height, width = forecast.shape
        rows, cols = features.shape[-2:]
        wind = F.pixel_shuffle(self.wind(features), self.patch)
        wind = wind.masked_fill(~F.pad(self.ocean, padding), 0)

        def tokens(field, heads):
            return (field.reshape(batch, leads, heads, self.response_width, rows, cols)
                    .permute(0, 4, 5, 2, 1, 3).reshape(-1, heads, leads, self.response_width))

        def grid(sequence):
            return (sequence.reshape(batch, rows, cols, leads, self.response_width)
                    .permute(0, 3, 4, 1, 2).reshape(batch * leads, self.response_width, rows, cols))

        query = tokens(self.query(features), 2)
        key = tokens(self.key(features), 1).expand(-1, 2, -1, -1)
        value = tokens(self.wind_value(F.pixel_unshuffle(wind, self.patch)), 1).expand_as(key)
        lead_mask = torch.eye(leads, device=query.device, dtype=torch.bool) if self.current_lead_only else None
        flow, wave = F.scaled_dot_product_attention(
            query, key, value, attn_mask=lead_mask, is_causal=not self.current_lead_only
        ).unbind(1)
        response = torch.cat((self.flow_response(grid(flow)), self.wave_response(grid(wave))), dim=1)
        sea = F.pixel_shuffle(self.ocean_residual(features) + response, self.patch)
        delta = torch.cat((sea, wind), dim=1)[..., :height, :width]
        return (forecast + delta.unflatten(0, (batch, leads)).float()).masked_fill(~self.ocean, 0)


class PnPOceanCorrector(nn.Module):
    def __init__(self, upstream, ocean, lat_range):
        super().__init__()
        path = upstream / "correction_agent_more_spheres/networks/DSLCast_coupler.py"
        spec = importlib.util.spec_from_file_location("ocean_dslcast_coupler", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.corrector = module.DSLCast(None, img_size=tuple(ocean.shape), patch_size=(4, 4),
                                        in_chans=12, out_chans=8, feat_dim=32, dec_feat_dim=32,
                                        enc_layers=4, dec_layers=2, adv_stride=4, refine_hidden=32,
                                        path_drop=0., lat_range=lat_range)
        self.register_buffer("ocean", torch.as_tensor(ocean, dtype=torch.bool), persistent=False)

    def forward(self, forecast, latest_partitions):
        inputs = corrector_inputs(forecast, latest_partitions, self.ocean)
        output = self.corrector(inputs.flatten(0, 1)).unflatten(0, forecast.shape[:2])
        return output.float().masked_fill(~self.ocean, 0)

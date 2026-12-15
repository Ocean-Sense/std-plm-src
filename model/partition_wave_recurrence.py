"""Correct wave height through a recurrent budget for the three wave partitions."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from model.wave_partitions import decode_partitions


class PartitionWaveRecurrence(nn.Module):
    def __init__(self, response, coordinates, normalization, *, upstream):
        super().__init__()
        self.response = response.requires_grad_(False)
        self.upstream = upstream
        self.patch = response.patch
        self.budget = nn.Conv2d(response.embed.out_channels, 4 * self.patch**2, 1)
        nn.init.zeros_(self.budget.weight)
        nn.init.constant_(self.budget.bias, -3.0)

        coords = torch.as_tensor(coordinates, dtype=torch.float32)
        rows, cols = response.ocean.shape
        lat, lon = coords[..., 0], coords[..., 1]
        if coords.shape != (rows, cols, 2) or not torch.isfinite(coords).all() or min(rows, cols) < 2:
            raise ValueError("Expected a finite regional latitude-longitude grid.")
        lat_step, lon_step = (lat[-1, 0] - lat[0, 0]) / (rows - 1), (lon[0, -1] - lon[0, 0]) / (cols - 1)
        if (lat.abs() >= 90).any() or not (
            lat_step != 0 and lon_step != 0
            and torch.allclose(lat, (lat[0, 0] + lat_step * torch.arange(rows))[:, None], atol=1e-4)
            and torch.allclose(lon, (lon[0, 0] + lon_step * torch.arange(cols))[None, :], atol=1e-4)
        ):
            raise ValueError("Wave transport requires a regular regional grid.")
        y, x = torch.meshgrid(torch.linspace(-1, 1, rows), torch.linspace(-1, 1, cols), indexing="ij")
        self.register_buffer("grid", torch.stack((x, y), -1), persistent=False)
        cell_x = 111_200 * lon_step * lat.deg2rad().cos()
        cell_y = torch.full_like(cell_x, 111_200 * lat_step)
        xy_per_metre = torch.stack((2 / ((cols - 1) * cell_x), 2 / ((rows - 1) * cell_y)), -1)
        self.register_buffer("xy_per_metre", xy_per_metre, persistent=False)
        # Route masks sample at no more than half the narrowest grid cell.
        max_travel = 3 * 3600 * 9.81 * 18 / (4 * math.pi)
        steps = math.ceil(2 * max_travel / float(torch.minimum(cell_x.abs(), cell_y.abs()).min()))
        self.register_buffer("route_steps", torch.linspace(0, 1, steps + 1)[1:], persistent=False)
        mean, std = (torch.as_tensor(values, dtype=torch.float32) for values in normalization)
        self.register_buffer("mean", mean.view(1, 1, 8, 1, 1), persistent=False)
        self.register_buffer("std", std.view(1, 1, 8, 1, 1), persistent=False)

    def routes(self, direction, period, valid_state, valid_ray):
        batch, partitions, height, width, _ = direction.shape
        speed = 9.81 * period.clamp(2, 18) / (4 * math.pi)
        offset = (3 * 3600 * speed)[..., None] * direction * self.xy_per_metre
        trace = self.grid.unsqueeze(-2) + offset.unsqueeze(-2) * self.route_steps.view(1, 1, 1, 1, -1, 1)
        trace = trace.reshape(batch * partitions, height * width, -1, 2)
        water = self.response.ocean.float().expand(batch * partitions, 1, height, width)
        wet = F.grid_sample(water, trace, mode="nearest", align_corners=True)
        wet = wet.reshape(batch, partitions, height, width, -1).bool().all(-1)
        departure = (self.grid + offset).reshape(batch * partitions, height, width, 2)
        support = F.grid_sample(valid_state.reshape(batch * partitions, 1, height, width).float(),
                                departure, align_corners=True)
        supported = support.reshape(batch, partitions, height, width) >= 1 - 1e-5
        return departure, valid_ray & wet & supported

    def forward(self, forecast, latest_partitions):
        batch, leads, _, height, width = forecast.shape
        with torch.no_grad():
            features, pad = self.response.encode(forecast, latest_partitions)
            fixed = self.response.correct(forecast, features, pad)
            physical = forecast.float() * self.std + self.mean
            wind = fixed[:, :, 6:] * self.std[:, :, 6:] + self.mean[:, :, 6:]
            current = fixed[:, :, :2] * self.std[:, :, :2] + self.mean[:, :, :2]
            fields, known = decode_partitions(latest_partitions)
            fields, known = fields.movedim(-2, 1), known.movedim(-2, 1)
            observed = fields[..., 0].square()
            total = observed.sum(1, keepdim=True)
            complete = known[..., 0].all(1, keepdim=True) & (total > 0) & self.response.ocean
            fractions = observed / total.clamp_min(1e-8)
            anchor = physical[:, :, 2:3].clamp_min(0).square() * fractions[:, None]
            direction = fields[..., 2:]
            rays = complete & known[..., 1] & known[..., 2]
            grid, routed = self.routes(direction, fields[..., 1], complete.expand_as(observed), rays)
            propagation = -direction[:, 0].movedim(-1, 1).unsqueeze(1)
            along_before = ((physical[:, :, 6:] - current) * propagation).sum(2).clamp_min(0)
            along_after = ((wind - current) * propagation).sum(2).clamp_min(0)
            forcing = ((along_after.square() - along_before.square()) / 100).tanh() * rays[:, :1]

        coefficients = F.pixel_shuffle(self.budget(features), self.patch)[..., :height, :width]
        coefficients = coefficients.unflatten(0, (batch, leads)).float().sigmoid()
        memory = coefficients[:, :, :3] * routed[:, None]
        source = coefficients[:, :, 3] * forcing * (anchor[:, :, 0] + .05 * anchor.sum(2))
        source = torch.stack((source, torch.zeros_like(source), torch.zeros_like(source)), dim=2)
        previous = observed
        heights = []
        for lead in range(leads):
            incoming = previous
            if self.upstream:
                incoming = F.grid_sample(previous.reshape(-1, 1, height, width), grid, align_corners=True)
                incoming = incoming.reshape_as(previous)
            previous = (torch.lerp(anchor[:, lead], incoming, memory[:, lead]) + source[:, lead]).clamp_min(0)
            height_m = previous.sum(1).clamp_min(1e-8).sqrt()
            heights.append(torch.where(complete[:, 0], height_m, physical[:, lead, 2]))
        height_norm = (torch.stack(heights, 1).unsqueeze(2) - self.mean[:, :, 2:3]) / self.std[:, :, 2:3]
        return torch.cat((fixed[:, :, :2], height_norm.masked_fill(~self.response.ocean, 0), fixed[:, :, 3:]), dim=2)

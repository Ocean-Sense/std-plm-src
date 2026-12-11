"""Sparse, coupled transport of wind, surface currents and partition wave moments."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from model.wave_partitions import decode_partitions


class Route(NamedTuple):
    grid: torch.Tensor
    weights: torch.Tensor


class CoupledOceanGraph(nn.Module):
    """One node per wet patch per field, with a directed route for each three-hour step."""

    def __init__(self, ocean, coords, normalization, leads, width=24, patch=2):
        super().__init__()
        self.leads = leads
        self.patch = patch
        self.width = width
        ocean = torch.as_tensor(ocean, dtype=torch.bool)
        height, longitude = ocean.shape
        self.padding = (0, -longitude % patch, 0, -height % patch)
        self.register_buffer("ocean", ocean, persistent=False)
        wet = F.avg_pool2d(F.pad(ocean[None, None].float(), self.padding), patch)
        self.register_buffer("wet", wet > 0, persistent=False)
        rows, cols = wet.shape[-2:]
        coords = torch.as_tensor(coords, dtype=torch.float32)
        if min(rows, cols) < 2 or coords.shape != (height, longitude, 2):
            raise ValueError("Expected a regional latitude-longitude grid with at least two patches per axis.")
        lat_step = (coords[-1, 0, 0] - coords[0, 0, 0]) / (height - 1)
        lon_step = (coords[0, -1, 1] - coords[0, 0, 1]) / (longitude - 1)
        lat = coords[0, 0, 0] + (torch.arange(rows) * patch + (patch - 1) / 2) * lat_step
        north = torch.full_like(lat, 2 / ((rows - 1) * lat_step * patch * 111_200))
        east = 2 / ((cols - 1) * lon_step * patch * 111_200 * lat.deg2rad().cos())
        self.register_buffer("grid_per_metre", torch.stack((east, north), -1)[:, None], persistent=False)
        y, x = torch.meshgrid(torch.linspace(-1, 1, rows), torch.linspace(-1, 1, cols), indexing="ij")
        self.register_buffer("grid", torch.stack((x, y), -1), persistent=False)
        offsets = torch.tensor([[0., 0.], [-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
        self.register_buffer("offsets", offsets * torch.tensor([2 / (cols - 1), 2 / (rows - 1)]),
                             persistent=False)
        yy, xx = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
        boundary = (xx < 3) | (xx >= cols - 3) | (yy < 3) | (yy >= rows - 3)
        self.register_buffer("boundary", boundary, persistent=False)
        mean, std = [torch.as_tensor(value, dtype=torch.float32).view(1, 8, 1, 1) for value in normalization]
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

        self.frame = nn.Sequential(nn.Conv2d(104, width, 1), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))
        self.field = nn.Parameter(torch.zeros(4, width, 1, 1))
        self.motion = nn.Conv2d(width, 2, 1)
        self.query = nn.Conv2d(width, 4, 1)
        self.key = nn.Conv2d(width, 4, 1)
        self.stay = nn.Conv2d(width, 1, 1)
        self.memory = nn.Conv2d(width + 12, width, 1)
        self.wind_update = nn.Conv2d(width, 2, 1)
        self.flow_update = nn.Conv2d(width + 2, 2, 1)
        self.wave_update = nn.Conv2d(width + 2, 7, 1)
        self.period_update = nn.Conv2d(width, 1, 1)
        for head in (self.motion, self.wind_update, self.flow_update, self.period_update):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.zeros_(self.wave_update.weight)
        with torch.no_grad():
            self.wave_update.bias.copy_(torch.tensor([7., -7., -7., -7., 0., 0., 1.]))

    def pool(self, values, valid):
        shape = values.shape
        channels = shape[-3]
        values, valid = values.reshape(-1, channels, *shape[-2:]), valid.reshape(-1, channels, *shape[-2:])
        weight = F.avg_pool2d(F.pad(valid.float(), self.padding), self.patch)
        pooled = F.avg_pool2d(F.pad(values.masked_fill(~valid, 0), self.padding), self.patch)
        result_shape = (*shape[:-2], *weight.shape[-2:])
        return (pooled / weight.clamp_min(1e-6)).reshape(result_shape), (weight > 0).reshape(result_shape)

    @staticmethod
    def moments(height, period, bearing):
        energy = height.clamp_min(0).square() / 16
        return torch.cat((energy, energy * period / 10, energy * bearing), dim=-3)

    def history_states(self, history, observed, partitions):
        batch, steps = history.shape[:2]
        height, longitude = self.ocean.shape
        physical = history.reshape(batch, steps, height, longitude, 8).movedim(-1, 2) * self.std + self.mean
        observed = observed.reshape(batch, steps, height, longitude, 8).movedim(-1, 2) & self.ocean
        fields, known = decode_partitions(partitions, physical=True)
        fields, known = fields.permute(0, 1, 4, 5, 2, 3), known.permute(0, 1, 4, 5, 2, 3)
        waves = self.moments(fields[:, :, :, :1], fields[:, :, :, 1:2], fields[:, :, :, 2:4])
        waves, available = self.pool(waves, known & self.ocean)
        bulk = self.moments(physical[:, :, 2:3], physical[:, :, 5:6], physical[:, :, 3:5])
        bulk, bulk_valid = self.pool(bulk, observed[:, :, [2, 5, 3, 4]])
        # Preserve each partition's period and bearing while closing the bulk energy budget.
        partition_energy = waves[:, :, :, :1].sum(dim=2)
        has_partitions = partition_energy > 0
        scale = torch.where(bulk_valid[:, :, :1] & has_partitions,
                            bulk[:, :, :1] / partition_energy.clamp_min(1e-8), 1.)
        waves = waves * scale.unsqueeze(2)
        fallback = ~has_partitions & bulk_valid[:, :, :1]
        waves = torch.cat((torch.where(fallback, bulk, waves[:, :, 0]).unsqueeze(2), waves[:, :, 1:]), dim=2)
        wind, wind_valid = self.pool(physical[:, :, 6:8] / 10, observed[:, :, 6:8])
        flow, flow_valid = self.pool(physical[:, :, :2], observed[:, :, :2])
        vector = torch.stack((wind, flow), dim=2)
        vector_valid = torch.stack((wind_valid, flow_valid), dim=2)
        vector = torch.cat((vector, torch.zeros_like(vector)), dim=3)
        vector_valid = torch.cat((vector_valid, torch.zeros_like(vector_valid)), dim=3)
        available = torch.cat((torch.where(fallback, bulk_valid, available[:, :, 0]).unsqueeze(2),
                               available[:, :, 1:]), dim=2)
        return (torch.cat((vector, waves), dim=2), torch.cat((vector_valid, available), dim=2),
                bulk, bulk_valid)

    def encode_window(self, states, valid, bulk, bulk_valid):
        batch, frames, fields, _, height, longitude = states.shape
        padding = (0, 0, 0, 0, 0, 0, 0, 0, 4 - frames, 0)
        raw = F.pad(states, padding)
        mask = F.pad(valid, padding)
        diff_mask = F.pad(mask[:, 1:] & mask[:, :-1], (0, 0, 0, 0, 0, 0, 0, 0, 1, 0))
        differences = (raw - raw.roll(1, 1)).masked_fill(~diff_mask, 0)
        counts = mask.cumsum(1)
        prefix = raw.masked_fill(~mask, 0).cumsum(1) / counts.clamp_min(1)
        # Include bulk-wave context without a route or an independent bulk-wave forecast head.
        encoded = torch.cat((raw, prefix, differences, mask, diff_mask, counts / 4), dim=3)
        encoded = encoded.transpose(1, 2).flatten(2, 3)
        context = torch.cat((bulk, bulk_valid), dim=1)[:, None].expand(-1, fields, -1, -1, -1)
        features = torch.cat((encoded, context), dim=2)
        result = self.frame(features.reshape(-1, 104, height, longitude))
        result = result.reshape(batch, fields, self.width, height, longitude)
        return (result + self.field[[0, 1, 2, 3, 3]]) * self.wet

    def make_route(self, state, features, current, field_slice=slice(None), valid=None):
        batch, _, _, height, longitude = state.shape
        flat = features[:, field_slice].flatten(0, 1)
        fields = features[:, field_slice].shape[1]
        learned = self.motion(flat).float().tanh().movedim(1, -1).reshape(batch, fields, height, longitude, 2)
        speed = state.new_tensor([16., 2., 2., 2., 2.])[field_slice]
        learned = learned * speed.view(1, fields, 1, 1, 1)
        wave = state[:, 2:]
        period = (10 * wave[:, :, 1] / wave[:, :, 0].clamp_min(1e-5)).clamp(2, 18)
        direction = F.normalize(wave[:, :, 2:4], dim=2, eps=1e-4).movedim(2, -1)
        departure = direction * (9.81 * period[..., None] / (4 * math.pi))
        departure = departure - current.movedim(1, -1).unsqueeze(1).clamp(-5, 5)
        departure = torch.cat((torch.zeros_like(departure[:, :1]), -current.movedim(1, -1).unsqueeze(1),
                               departure), dim=1)
        center = (departure[:, field_slice] + learned) * (10_800 * self.grid_per_metre)
        displacements = torch.cat((torch.zeros_like(center[..., None, :]), center[..., None, :] + self.offsets), dim=-2)
        grid = self.grid[..., None, :] + displacements
        samples = grid.reshape(batch * fields, height, longitude * 6, 2)
        # Check intermediate points against the wet graph, including its open boundary.
        trace = self.grid[..., None, None, :] + displacements[..., None, :] * state.new_tensor(
            [0.25, 0.5, 0.75, 1.]).view(1, 1, 1, 1, 1, 4, 1)
        wet = self.wet.float().expand(batch * fields, -1, -1, -1)
        legal = F.grid_sample(wet, trace.reshape(batch * fields, height, longitude * 24, 2),
                              mode="nearest", align_corners=True).reshape(batch * fields, height, longitude, 6, 4)
        legal = legal.bool().all(-1) & (grid.abs() <= 1.00001).all(-1).flatten(0, 1)
        if valid is not None:
            support = valid[:, field_slice].flatten(0, 1).float()
            read = F.grid_sample(support, samples, mode="nearest", align_corners=True)
            legal = legal & read.reshape_as(legal).bool()
        legal[..., 0] |= ~legal.any(-1)
        keys = F.grid_sample(self.key(flat).float(), samples, align_corners=True).reshape(-1, 4, height, longitude, 6)
        logits = (self.query(flat).float().unsqueeze(-1) * keys).sum(1) / 2
        logits = logits + F.pad(self.stay(flat).float().movedim(1, -1), (0, 5))
        weights = logits.masked_fill(~legal, -torch.inf).softmax(-1)
        return Route(samples, weights)

    def transport(self, route, state):
        batch, fields, channels, height, longitude = state.shape
        sampled = F.grid_sample(state.flatten(0, 1).float(), route.grid, align_corners=True)
        sampled = sampled.reshape(batch * fields, channels, height, longitude, 6)
        return (sampled * route.weights.unsqueeze(1)).sum(-1).reshape_as(state)

    def advance(self, state, features):
        vectors_only, waves_only = slice(0, 2), slice(2, None)
        route = self.make_route(state, features, state[:, 1, :2], vectors_only)
        carried = self.transport(route, state[:, :2])
        wind = carried[:, 0, :2] + 0.15 * self.wind_update(features[:, 0]).float().tanh()
        relative = wind - state[:, 1, :2] / 10
        stress = relative * relative.norm(dim=1, keepdim=True)
        flow_context = torch.cat((features[:, 1], stress), dim=1)
        flow = carried[:, 1, :2] + 0.15 * self.flow_update(flow_context).float().tanh()

        # Re-evaluate the wave departure point after computing the coupled current.
        route = self.make_route(state, features, (state[:, 1, :2] + flow) / 2, waves_only)
        wave = self.transport(route, state[:, 2:])
        relative = wind - flow / 10
        flow_input = relative.unsqueeze(1).expand(-1, 3, -1, -1, -1)
        rates = self.wave_update(torch.cat((features[:, 2:], flow_input), dim=2).flatten(0, 1))
        rates = rates.unflatten(0, (state.shape[0], 3)).float()
        survival = rates[:, :, :1].sigmoid()
        direction = -F.normalize(wave[:, :, 2:4], dim=2, eps=1e-4)
        wind_direction = F.normalize(relative, dim=1, eps=1e-4).unsqueeze(1)
        projection = (flow_input * direction).sum(2, keepdim=True).clamp_min(0)
        growth = F.softplus(rates[:, :1, 1:2]) * (projection[:, :1].square() + 0.1 * relative.square().sum(1)[:, None, None])
        growth = torch.cat((growth, torch.zeros_like(rates[:, 1:, 1:2])), dim=1)
        local = 0.05 * F.softplus(rates[:, :, 2:3])
        boundary = 0.1 * F.softplus(rates[:, :, 3:4]) * self.boundary
        source_period = rates[:, :, 4:5].sigmoid() * 1.6 + 0.2
        local_direction = F.normalize(wave[:, :, 2:4] + 0.05 * rates[:, :, 5:7].tanh(), dim=2, eps=1e-4)
        sources = tuple(source * self.wet for source in (growth, local, boundary))
        growth_moments = torch.cat((growth, growth * source_period, -growth * wind_direction), dim=2)
        local_energy = local + boundary
        local_moments = torch.cat((local_energy, local_energy * source_period, local_energy * local_direction), dim=2)
        transported = wave
        wave = survival * transported + growth_moments + local_moments
        vectors = torch.stack((wind, flow), dim=1)
        vectors = torch.cat((vectors, torch.zeros_like(vectors)), dim=2)
        next_state = torch.cat((vectors, wave), dim=1) * self.wet
        carried = torch.cat((carried, transported), dim=1)
        return next_state, next_state - carried, (route, survival * self.wet, sources)

    def update_memory(self, features, old_features, state, residual, valid):
        inputs = torch.cat((features, state, residual, valid), dim=2).flatten(0, 1)
        update = self.memory(inputs).unflatten(0, (-1, 5)).tanh()
        return (0.75 * old_features + 0.25 * update) * self.wet

    def decode(self, state, features):
        height, longitude = state.shape[-2:]
        wave = state[:, 2:].sum(1)
        energy = wave[:, :1].clamp_min(1e-6)
        period = 10 * wave[:, 1:2] / energy
        period = period * (1 + 0.25 * self.period_update(features[:, 2:].mean(1)).float().tanh())
        output = torch.cat((state[:, 1, :2], wave, period, 10 * state[:, 0, :2]), dim=1)
        size = (height * self.patch, longitude * self.patch)
        water = F.interpolate(self.wet.float(), size=size, mode="bilinear", align_corners=False).clamp_min(1e-6)
        output = F.interpolate(output, size=size, mode="bilinear", align_corners=False) / water
        height_m = 4 * output[:, 2:3].clamp_min(1e-6).sqrt()
        angle = F.normalize(output[:, 4:6], dim=1, eps=1e-4)
        physical = torch.cat((output[:, :2], height_m, angle, output[:, 6:]), dim=1)
        return ((physical[..., :self.ocean.shape[0], :self.ocean.shape[1]] - self.mean) / self.std) * self.ocean

    def forward(self, history, observed, partitions, *, train_aux=False, return_trace=False):
        states, valid, bulk, bulk_valid = self.history_states(history, observed, partitions)
        features = self.encode_window(states[:, :1], valid[:, :1], bulk[:, 0], bulk_valid[:, 0])
        history_loss = states.new_zeros(())
        for step in range(1, states.shape[1]):
            previous, state = states[:, step - 1], states[:, step]
            if train_aux and step == states.shape[1] - 1:
                historical_prediction, _, _ = self.advance(previous, features)
                error = (historical_prediction - state).abs().masked_fill(~valid[:, step], 0)
                history_loss = error.sum() / valid[:, step].sum().clamp_min(1)
            route = self.make_route(previous, features, previous[:, 1, :2], valid=valid[:, step - 1, :, :1])
            residual = (state - self.transport(route, previous)).masked_fill(~valid[:, step], 0)
            window = slice(max(0, step - 3), step + 1)
            encoded = self.encode_window(states[:, window], valid[:, window], bulk[:, step], bulk_valid[:, step])
            features = self.update_memory(encoded, features, state, residual, valid[:, step])
        state = states[:, -1]
        forecasts, moments, trace = [], [], []
        for _ in range(self.leads):
            next_state, residual, operators = self.advance(state, features)
            features = self.update_memory(features, features, next_state, residual, valid[:, -1])
            forecasts.append(self.decode(next_state, features))
            moments.append(next_state[:, 2:])
            if return_trace:
                trace.append(operators)
            state = next_state
        main, waves = torch.stack(forecasts, dim=1), torch.stack(moments, dim=1)
        if return_trace:
            return main, waves, trace
        return (main, waves, history_loss) if train_aux else main

    def partition_loss(self, pred, packed):
        fields, known = decode_partitions(packed, physical=True)
        height = fields[..., 0].movedim(-1, 2).unsqueeze(3)
        available = known[..., 0].movedim(-1, 2).unsqueeze(3) & self.ocean
        energy, valid = self.pool(height.square() / 16, available)
        target = 4 * energy.clamp_min(0).sqrt()
        response = 4 * pred[:, :, :, :1].clamp_min(1e-6).sqrt()
        wind = ((response[:, :, :1] - target[:, :, :1]).abs() * valid[:, :, :1]).sum()
        swell = (response[:, :, 1:] - target[:, :, 1:]).abs() * valid[:, :, 1:]
        swapped = (response[:, :, 1:] - target[:, :, 1:].flip(2)).abs() * valid[:, :, 1:].flip(2)
        return (wind + torch.minimum(swell.sum(2), swapped.sum(2)).sum()) / valid.sum().clamp_min(1)

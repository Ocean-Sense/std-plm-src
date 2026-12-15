"""Sparse, coupled transport of wind, surface currents and partition wave moments."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.wave_partitions import decode_partitions


class Route(NamedTuple):
    grid: torch.Tensor
    weights: torch.Tensor


class CoupledOceanGraph(nn.Module):
    """One node per wet grid cell per field, with a directed route every three hours."""

    def __init__(self, ocean, coords, normalization, leads, width=24):
        super().__init__()
        self.leads = leads
        self.width = width
        ocean = torch.as_tensor(ocean, dtype=torch.bool)
        rows, cols = ocean.shape
        self.register_buffer("wet", ocean[None, None], persistent=False)
        coords = torch.as_tensor(coords, dtype=torch.float32)
        if min(rows, cols) < 2 or coords.shape != (rows, cols, 2):
            raise ValueError("Expected a regional latitude-longitude grid with at least two cells per axis.")
        lat = coords[:, 0, 0]
        north = torch.full_like(lat, 2 / ((lat[-1] - lat[0]) * 111_200))
        east = 2 / ((coords[0, -1, 1] - coords[0, 0, 1]) * 111_200 * lat.deg2rad().cos())
        self.register_buffer("grid_per_metre", torch.stack((east, north), -1)[:, None], persistent=False)
        y, x = torch.meshgrid(torch.linspace(-1, 1, rows), torch.linspace(-1, 1, cols), indexing="ij")
        self.register_buffer("grid", torch.stack((x, y), -1), persistent=False)
        offsets = torch.tensor([[0., 0.], [-2., 0.], [2., 0.], [0., -2.], [0., 2.]])
        self.register_buffer("offsets", offsets * torch.tensor([2 / (cols - 1), 2 / (rows - 1)]),
                             persistent=False)
        yy, xx = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
        boundary = (xx < 6) | (xx >= cols - 6) | (yy < 6) | (yy >= rows - 6)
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
        self.flow_update = nn.Conv2d(width + 2, 3, 1)
        self.wave_update = nn.Conv2d(width + 2, 7, 1)
        self.bulk_update = nn.Conv2d(width + 7, 2, 1)
        for head in (self.motion, self.wind_update, self.flow_update, self.bulk_update):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.zeros_(self.wave_update.weight)
        with torch.no_grad():
            self.flow_update.bias[2] = -4.
            self.wave_update.bias.copy_(torch.tensor([7., -7., -7., -7., 0., 0., 1.]))

    @staticmethod
    def moments(height, period, bearing):
        energy = height.clamp_min(0).square() / 16
        return torch.cat((energy, energy * period / 10, energy * bearing), dim=-3)

    def history_states(self, history, observed, partitions):
        batch, steps = history.shape[:2]
        height, longitude = self.wet.shape[-2:]
        physical = history.reshape(batch, steps, height, longitude, 8).movedim(-1, 2) * self.std + self.mean
        observed = observed.reshape(batch, steps, height, longitude, 8).movedim(-1, 2) & self.wet
        fields, known = decode_partitions(partitions, physical=True)
        fields, known = fields.permute(0, 1, 4, 5, 2, 3), known.permute(0, 1, 4, 5, 2, 3)
        waves = self.moments(fields[:, :, :, :1], fields[:, :, :, 1:2], fields[:, :, :, 2:4])
        available = known & self.wet
        waves = waves.masked_fill(~available, 0)
        bulk = self.moments(physical[:, :, 2:3], physical[:, :, 5:6], physical[:, :, 3:5])
        bulk_valid = observed[:, :, [2, 5, 3, 4]] & observed[:, :, 2:3]
        bulk = bulk.masked_fill(~bulk_valid, 0)
        # Preserve each partition's period and bearing while closing the bulk energy budget.
        partition_energy = waves[:, :, :, :1].sum(dim=2)
        has_partitions = partition_energy > 0
        scale = torch.where(bulk_valid[:, :, :1] & has_partitions,
                            bulk[:, :, :1] / partition_energy.clamp_min(1e-8), 1.)
        waves = waves * scale.unsqueeze(2)
        fallback = ~has_partitions & bulk_valid[:, :, :1]
        waves = torch.cat((torch.where(fallback, bulk, waves[:, :, 0]).unsqueeze(2), waves[:, :, 1:]), dim=2)
        wind_valid, flow_valid = observed[:, :, 6:8], observed[:, :, :2]
        wind = (physical[:, :, 6:8] / 10).masked_fill(~wind_valid, 0)
        flow = physical[:, :, :2].masked_fill(~flow_valid, 0)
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
        # Condition the graph on the observed bulk-wave context.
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

    def transport_history(self, state, features, valid):
        route = self.make_route(state, features, state[:, 1, :2], valid=valid)
        return self.transport(route, state)

    def transport_waves(self, state, features, current):
        route = self.make_route(state, features, current, slice(2, None))
        return self.transport(route, state[:, 2:]), route

    def advance_current(self, state, features, carried, stress, current_change):
        flow_context = torch.cat((features[:, 1], stress), dim=1)
        flow_delta, flow_mix = self.flow_update(flow_context).float().split((2, 1), dim=1)
        flow = torch.lerp(state[:, 1, :2], carried[:, 1, :2], flow_mix.sigmoid())
        flow = flow + 0.15 * flow_delta.tanh()
        return flow

    def advance(self, state, features, current_change=None):
        route = self.make_route(state, features, state[:, 1, :2], slice(0, 2))
        carried = self.transport(route, state[:, :2])
        wind = carried[:, 0, :2] + 0.15 * self.wind_update(features[:, 0]).float().tanh()
        relative = wind - state[:, 1, :2] / 10
        stress = relative * relative.norm(dim=1, keepdim=True)
        flow = self.advance_current(state, features, carried, stress, current_change)

        # Use the mean current over the step to transport the wave state.
        transported, route = self.transport_waves(state, features, (state[:, 1, :2] + flow) / 2)
        wave, scale, sources = self.update_waves(state[:, 2:], transported, features[:, 2:], wind - flow / 10)
        vectors = torch.stack((wind, flow), dim=1)
        vectors = torch.cat((vectors, torch.zeros_like(vectors)), dim=2)
        next_state = torch.cat((vectors, wave), dim=1) * self.wet
        carried = torch.cat((carried, transported), dim=1)
        return next_state, next_state - carried, (route, scale * self.wet, sources)

    def update_waves(self, previous_wave, wave, features, relative):
        flow_input = relative.unsqueeze(1).expand(-1, 3, -1, -1, -1)
        rates = self.wave_update(torch.cat((features, flow_input), dim=2).flatten(0, 1))
        rates = rates.unflatten(0, (wave.shape[0], 3)).float()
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
        return survival * wave + growth_moments + local_moments, survival, sources

    def update_memory(self, features, old_features, state, residual, valid):
        inputs = torch.cat((features, state, residual, valid), dim=2).flatten(0, 1)
        update = self.memory(inputs).unflatten(0, (-1, 5)).tanh()
        return (0.75 * old_features + 0.25 * update) * self.wet

    @staticmethod
    def bulk_descriptors(wave):
        period = wave[:, 1:2] / wave[:, :1].clamp_min(1e-6)
        bearing = F.normalize(wave[:, 2:4], dim=1, eps=1e-4)
        return torch.cat((period, bearing), dim=1)

    def bulk_update_context(self, bulk_state, wave, previous_wave, features):
        graph_delta = wave.sum(1) - previous_wave.sum(1)
        return torch.cat((features[:, 2:].mean(1), graph_delta, bulk_state), dim=1)

    @staticmethod
    def rotate_bearing(bearing, rotation):
        sin, cos = bearing.chunk(2, dim=1)
        return torch.cat((sin * rotation.cos() + cos * rotation.sin(),
                          cos * rotation.cos() - sin * rotation.sin()), dim=1)

    def advance_bulk(self, bulk_state, wave, previous_wave, features, *, wave_residual=None):
        context = self.bulk_update_context(bulk_state, wave, previous_wave, features)
        period_delta, rotation = self.bulk_update(context).float().tanh().chunk(2, dim=1)
        period = (bulk_state[:, :1] + 0.1 * period_delta).clamp_min(0)
        bearing = self.rotate_bearing(bulk_state[:, 1:], (math.pi / 6) * rotation)
        return torch.cat((period, bearing), dim=1) * self.wet

    def decode(self, state, bulk_state):
        height_m = 4 * state[:, 2:, 0].sum(1, keepdim=True).clamp_min(1e-6).sqrt()
        physical = torch.cat((state[:, 1, :2], height_m, bulk_state[:, 1:], 10 * bulk_state[:, :1],
                              10 * state[:, 0, :2]), dim=1)
        return ((physical - self.mean) / self.std) * self.wet

    def history_step(self, features, frames, valid, bulk, bulk_valid):
        previous, state = frames[:, -2], frames[:, -1]
        carried = self.transport_history(previous, features, valid[:, -2, :, :1])
        residual = (state - carried).masked_fill(~valid[:, -1], 0)
        encoded = self.encode_window(frames, valid, bulk, bulk_valid)
        return self.update_memory(encoded, features, state, residual, valid[:, -1])

    def initial_bulk(self, state, bulk, bulk_valid):
        observed_bulk = self.bulk_descriptors(bulk[:, -1])
        partition_bulk = self.bulk_descriptors(state[:, 2:].sum(1))
        has_bearing = bulk_valid[:, -1, 2:].all(1, keepdim=True) & (bulk[:, -1, :1] > 0)
        bulk_state = torch.where(torch.cat((bulk_valid[:, -1, 1:2], has_bearing.expand(-1, 2, -1, -1)), dim=1),
                                 observed_bulk, partition_bulk)
        no_bearing = bulk_state[:, 1:].square().sum(1, keepdim=True) < 1e-6
        return bulk_state + torch.cat((torch.zeros_like(bulk_state[:, :2]), no_bearing), dim=1) * self.wet

    def forward(self, history, observed, partitions, *, train_aux=False, return_trace=False, checkpoint_steps=False):
        recompute = checkpoint_steps and torch.is_grad_enabled()

        def step_forward(operation, *inputs):
            if recompute:
                return checkpoint(operation, *inputs, use_reentrant=False, preserve_rng_state=False)
            return operation(*inputs)

        states, valid, bulk, bulk_valid = self.history_states(history, observed, partitions)
        features = step_forward(self.encode_window, states[:, :1], valid[:, :1], bulk[:, 0], bulk_valid[:, 0])
        history_loss = states.new_zeros(())
        for step in range(1, states.shape[1]):
            if train_aux and step == states.shape[1] - 1:
                historical_prediction, _, _ = step_forward(self.advance, states[:, step - 1], features)
                state = states[:, step]
                error = (historical_prediction - state).abs().masked_fill(~valid[:, step], 0)
                history_loss = error.sum() / valid[:, step].sum().clamp_min(1)
            window = slice(max(0, step - 3), step + 1)
            features = step_forward(self.history_step, features, states[:, window], valid[:, window],
                                    bulk[:, step], bulk_valid[:, step])
        state = states[:, -1]
        bulk_state = self.initial_bulk(state, bulk, bulk_valid)
        forecasts, moments, trace = [], [], []
        for _ in range(self.leads):
            next_state, residual, operators = step_forward(self.advance, state, features)
            bulk_state = self.advance_bulk(bulk_state, next_state[:, 2:], state[:, 2:], features,
                                           wave_residual=residual[:, 2:])
            features = self.update_memory(features, features, next_state, residual, valid[:, -1])
            forecasts.append(self.decode(next_state, bulk_state))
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
        valid = known[..., 0].movedim(-1, 2).unsqueeze(3) & self.wet
        response = 4 * pred[:, :, :, :1].clamp_min(1e-6).sqrt()
        wind = ((response[:, :, :1] - height[:, :, :1]).abs() * valid[:, :, :1]).sum()
        swell = (response[:, :, 1:] - height[:, :, 1:]).abs() * valid[:, :, 1:]
        swapped = (response[:, :, 1:] - height[:, :, 1:].flip(2)).abs() * valid[:, :, 1:].flip(2)
        return (wind + torch.minimum(swell.sum(2), swapped.sum(2)).sum()) / valid.sum().clamp_min(1)

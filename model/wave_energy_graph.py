"""Area-weighted wave transport, sources and bulk bearing on the native ocean grid."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from model.coupled_ocean_graph import CoupledOceanGraph


class WaveDistribution(NamedTuple):
    destinations: torch.Tensor
    weights: torch.Tensor
    exits: torch.Tensor


def bearing_change(before, after, dim):
    sin_before, cos_before = before.unbind(dim)
    sin_after, cos_after = after.unbind(dim)
    return torch.stack((cos_before * sin_after - sin_before * cos_after,
                        cos_before * cos_after + sin_before * sin_after), dim=dim)


class WaveEnergyGraph(CoupledOceanGraph):
    """Three wave partitions with shared moment transport and bounded source terms."""

    def __init__(self, ocean, coords, normalization, leads, width=24, *, redistribute=True, update_direction=True):
        if update_direction and not redistribute:
            raise ValueError("The transport-driven bearing update requires outgoing wave transport.")
        super().__init__(ocean, coords, normalization, leads, width)
        self.redistribute = redistribute
        self.wave_update = nn.Conv2d(width + 7, 6, 1)
        nn.init.zeros_(self.wave_update.weight)
        nn.init.zeros_(self.wave_update.bias)
        self.turn_update = None
        if update_direction:
            self.bulk_update = nn.Conv2d(width + 7, 1, 1)
            self.turn_update = nn.Conv2d(width + 14, 3, 1)
            for head in (self.bulk_update, self.turn_update):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        if redistribute:
            rows, cols = self.wet.shape[-2:]
            yy, xx = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
            half_extent = self.grid.new_tensor([(cols - 1) / 2, (rows - 1) / 2])
            pixels_per_metre = self.grid_per_metre * half_extent
            # Maximum drift uses an 18 s wave, 5 m/s current and 2 m/s learned offset per axis.
            group_speed = 9.81 * 18 / (4 * math.pi)
            max_trip = 10_800 * (group_speed + 7) * pixels_per_metre.abs().max().item() + 2
            steps = math.ceil(max_trip)
            self.register_buffer("cells", torch.stack((xx, yy), -1).float(), persistent=False)
            self.register_buffer("half_extent", half_extent, persistent=False)
            self.register_buffer("pixels_per_metre", pixels_per_metre, persistent=False)
            self.register_buffer("wave_offsets", self.offsets * half_extent, persistent=False)
            self.register_buffer("trace_fractions", torch.linspace(1 / steps, 1, steps)[:, None], persistent=False)
            self.register_buffer("corners", torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]]), persistent=False)
            area = torch.as_tensor(coords, dtype=torch.float32)[..., 0].deg2rad().cos()
            self.register_buffer("cell_area", area.clamp_min(1e-6), persistent=False)

    @torch.no_grad()
    def blocked_paths(self, moves):
        batch, partitions, rows, cols, candidates, _ = moves.shape
        trace = self.cells[..., None, None, :] + moves[..., None, :] * self.trace_fractions
        trace = trace.reshape(batch * partitions, rows, -1, 2) / self.half_extent - 1
        land = (~self.wet).float().expand(batch * partitions, -1, -1, -1)
        # Zero padding marks points beyond the regional grid as open water.
        blocked = F.grid_sample(land, trace, mode="nearest", align_corners=True)
        return blocked.reshape(batch, partitions, rows, cols, candidates, -1).bool().any(-1)

    def make_distribution(self, wave, features, current, *, vectors=None, return_candidates=False):
        batch, partitions, _, rows, cols = wave.shape
        flat = features.flatten(0, 1)
        period = (10 * wave[:, :, 1] / wave[:, :, 0].clamp_min(1e-5)).clamp(2, 18)
        bearing = F.normalize(wave[:, :, 2:4], dim=2, eps=1e-4).movedim(2, -1)
        learned = 2 * self.motion(flat).float().tanh().movedim(1, -1).unflatten(0, (batch, partitions))
        # Stored directions are where waves come from. The shared motion head also predicts upstream offsets.
        group_speed = 9.81 * period[..., None] / (4 * math.pi)
        velocity = current.clamp(-5, 5).movedim(1, -1).unsqueeze(1) - bearing * group_speed - learned
        drift = velocity * (10_800 * self.pixels_per_metre)
        moves = torch.cat((torch.zeros_like(drift[..., None, :]), drift[..., None, :] + self.wave_offsets), dim=-2)
        destination = self.cells[..., None, :] + moves
        blocked = self.blocked_paths(moves)

        lower = destination.floor()
        dx, dy = (destination - lower).unbind(-1)
        fractions = torch.stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy), dim=-1)
        xx, yy = (lower.long()[..., None, :] + self.corners).unbind(-1)
        exits = (xx < 0) | (xx >= cols) | (yy < 0) | (yy >= rows)
        indices = yy.clamp(0, rows - 1) * cols + xx.clamp(0, cols - 1)
        allowed = exits | self.wet.flatten()[indices]
        # The stay edge guarantees a valid row, including at dry cells with zero donor energy.
        allowed[..., 0, 0] = True
        fractions = fractions.masked_fill(~allowed, 0)
        support = fractions.sum(-1, keepdim=True)
        legal = ~blocked & (support.squeeze(-1) >= 1e-6)
        legal[..., 0] = True
        samples = destination.reshape(batch * partitions, rows, -1, 2) / self.half_extent - 1
        keys = F.grid_sample(self.key(flat).float(), samples, padding_mode="border", align_corners=True)
        keys = keys.reshape(batch * partitions, 4, rows, cols, -1)
        logits = (self.query(flat).float().unsqueeze(-1) * keys).sum(1) / 2
        logits = logits + F.pad(self.stay(flat).float().movedim(1, -1), (0, moves.shape[-2] - 1))
        logits = logits.reshape_as(legal)
        if vectors is not None:
            logits = logits + self.edge_context(features, vectors, samples)
        probabilities = logits.masked_fill(~legal, -torch.inf).softmax(-1)
        weights = fractions / support.clamp_min(1e-6) * probabilities.unsqueeze(-1)
        route = WaveDistribution(indices.flatten(-2), weights.flatten(-2), exits.flatten(-2))
        if return_candidates:
            return route, (destination.detach(), legal, logits)
        return route

    def edge_context(self, features, vectors, samples):
        raise NotImplementedError("This variant only accepts wave node features.")

    def transport(self, route, state):
        if not isinstance(route, WaveDistribution):
            return super().transport(route, state)
        batch, partitions, channels, rows, cols = state.shape
        # Scatter area-integrated moments. Outside-grid edges keep their share of the budget.
        mass = (state.float() * self.cell_area * self.wet).flatten(-2)
        weights = route.weights.masked_fill(route.exits, 0).reshape(batch, partitions, 1, rows * cols, -1)
        outgoing = (mass.unsqueeze(-1) * weights).flatten(-2)
        indices = route.destinations.reshape(batch, partitions, 1, -1).expand_as(outgoing)
        arrived = torch.zeros_like(mass).scatter_add(-1, indices, outgoing)
        return arrived.reshape_as(state) / self.cell_area

    def transport_history(self, state, features, valid):
        if not self.redistribute:
            return super().transport_history(state, features, valid)
        current = state[:, 1, :2]
        route = self.make_route(state, features, current, slice(0, 2), valid=valid)
        vectors = self.transport(route, state[:, :2])
        wave = state[:, 2:].masked_fill(~valid[:, 2:], 0)
        route = self.make_distribution(wave, features[:, 2:], current)
        return torch.cat((vectors, self.transport(route, wave)), dim=1)

    def transport_waves(self, state, features, current):
        if not self.redistribute:
            return super().transport_waves(state, features, current)
        wave = state[:, 2:]
        route = self.make_distribution(wave, features[:, 2:], current)
        return self.transport(route, wave), route

    def update_waves(self, previous_wave, wave, features, relative):
        energy = wave[:, :, :1]
        log_energy = energy.log1p()
        net_transport = log_energy - previous_wave[:, :, :1].log1p()
        period = (wave[:, :, 1:2] / energy.clamp_min(1e-6)).clamp(0, 1.8)
        bearing = F.normalize(wave[:, :, 2:4], dim=2, eps=1e-4)
        wind = relative[:, None].expand(-1, wave.shape[1], -1, -1, -1)
        wind_from = -F.normalize(wind, dim=2, eps=1e-4)
        alignment = (bearing * wind_from).sum(2, keepdim=True)
        speed_squared = wind.square().sum(2, keepdim=True)
        wind_power = speed_squared / (1 + speed_squared)
        context = torch.cat((features, log_energy, net_transport, period, wind, alignment, wind_power), dim=2)
        rates = self.wave_update(context.flatten(0, 1)).float().unflatten(0, wave.shape[:2])
        rate, seed_logit, boundary_logit, source_period, boundary_bias = rates.split((1, 1, 1, 1, 2), dim=2)

        wind_rate = 0.25 * rate[:, :1].tanh()
        wind_input = wind_power[:, :1] * (0.1 + 0.9 * alignment[:, :1].clamp_min(0).square())
        wind_rate = torch.where(wind_rate > 0, wind_rate * wind_input, wind_rate)
        swell_rate = -0.25 * (rate[:, 1:] - 5).sigmoid()
        scale = torch.cat((wind_rate, swell_rate), dim=1).exp()
        seed = 0.1 * (seed_logit[:, :1] - 5).sigmoid() * wind_power[:, :1]
        seed = torch.cat((seed, torch.zeros_like(seed_logit[:, 1:])), dim=1) * self.wet
        boundary = 0.2 * (boundary_logit - 5).sigmoid() * (self.wet & self.boundary)
        source_period = 0.2 + 1.6 * source_period.sigmoid()
        # Scale directional moments by their energy and keep the boundary feedback bounded when bearings are missing.
        carried_bearing = wave[:, :, 2:4] / torch.maximum(energy, boundary).clamp_min(1e-4)
        previous_bearing = previous_wave[:, :, 2:4] / torch.maximum(previous_wave[:, :, :1], boundary).clamp_min(1e-4)
        boundary_bearing = torch.where(carried_bearing.norm(dim=2, keepdim=True) > 0.1,
                                      carried_bearing, previous_bearing) + 0.25 * boundary_bias.tanh()
        boundary_bearing = boundary_bearing / boundary_bearing.norm(dim=2, keepdim=True).clamp_min(1.)
        seeded = torch.cat((seed, seed * source_period, seed * wind_from), dim=2)
        arriving = torch.cat((boundary, boundary * source_period, boundary * boundary_bearing), dim=2)
        return scale * wave + seeded + arriving, scale, (seed, boundary)

    @staticmethod
    def moment_bearing(wave):
        energy, _, sin, cos = wave.unbind(1)
        vector = torch.stack((sin, cos), dim=1)
        length = vector.norm(dim=1, keepdim=True)
        coherence = (length / energy[:, None].clamp_min(0.05 ** 2 / 16)).clamp(0, 1)
        return F.normalize(vector, dim=1, eps=1e-6), coherence

    @staticmethod
    def signed_turn(before, after):
        sin, cos = bearing_change(before, after, dim=1).chunk(2, dim=1)
        supported = sin.square() + cos.square() > 1e-8
        return torch.atan2(sin.masked_fill(~supported, 0), cos.masked_fill(~supported, 1))

    def advance_bulk(self, bulk_state, wave, previous_wave, features, *, wave_residual=None):
        if self.turn_update is None:
            return super().advance_bulk(bulk_state, wave, previous_wave, features)
        if wave_residual is None:
            raise ValueError("The bearing update requires the change in moments from wave sources.")
        previous, carried, updated = (previous_wave.sum(1), (wave - wave_residual).sum(1), wave.sum(1))
        before, before_strength = self.moment_bearing(previous)
        transported, transport_strength = self.moment_bearing(carried)
        after, after_strength = self.moment_bearing(updated)
        bearing = bulk_state[:, 1:]

        context = self.bulk_update_context(bulk_state, wave, previous_wave, features)
        turn_context = torch.cat((context, carried - previous, before_strength, transport_strength, after_strength),
                                 dim=1)
        transport_gate, source_gate, residual_turn = self.turn_update(turn_context).float().chunk(3, dim=1)
        # When an incoming wave has no reliable local predecessor, use the current bulk bearing as the reference.
        minimum_strength = 0.1
        transport_confidence = (transport_strength - minimum_strength).clamp_min(0) / (1 - minimum_strength)
        source_confidence = (after_strength - minimum_strength).clamp_min(0) / (1 - minimum_strength)
        origin = torch.where(before_strength > minimum_strength, before, bearing)
        transported_turn = self.signed_turn(origin, transported) * transport_confidence * transport_gate.sigmoid()
        bearing = self.rotate_bearing(bearing, transported_turn)
        origin = torch.where(transport_strength > minimum_strength, transported, bearing)
        source_turn = self.signed_turn(origin, after) * source_confidence * source_gate.sigmoid()
        bearing = self.rotate_bearing(bearing, source_turn + (math.pi / 18) * residual_turn.tanh())
        period = (bulk_state[:, :1] + 0.1 * self.bulk_update(context).float().tanh()).clamp_min(0)
        return torch.cat((period, bearing), dim=1) * self.wet

    def turn_loss(self, pred, target, valid, history, observed):
        shape = self.wet.shape[-2:]
        issue = history[:, -1, :, 3:5].unflatten(1, shape).movedim(-1, 1).unsqueeze(1)
        issue_valid = observed[:, -1, :, 3:5].unflatten(1, shape).movedim(-1, 1).unsqueeze(1)
        scale = self.std[:, None, 3:5]
        mean = self.mean[:, None, 3:5]
        reference = torch.cat((issue, target[:, :, 3:5]), dim=1) * scale + mean
        forecast = torch.cat((issue, pred[:, :, 3:5].float()), dim=1) * scale + mean
        known = torch.cat((issue_valid, valid[:, :, 3:5]), dim=1).all(dim=2) & (reference.norm(dim=2) > 1e-4)
        supported = known[:, :-1] & known[:, 1:]
        reference, forecast = (F.normalize(x, dim=2, eps=1e-4) for x in (reference, forecast))
        true_turn = bearing_change(reference[:, :-1], reference[:, 1:], dim=2)
        pred_turn = bearing_change(forecast[:, :-1], forecast[:, 1:], dim=2)
        error = (pred_turn - true_turn).norm(dim=2) / 2
        return error.masked_fill(~supported, 0).sum() / supported.sum().clamp_min(1)

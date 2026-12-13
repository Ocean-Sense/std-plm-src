"""Lead-specific history references and causal evolution of directions on a frozen ocean graph."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.wave_partitions import decode_partitions


class NodeFrame(NamedTuple):
    scores: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor


class PhaseState(NamedTuple):
    current: torch.Tensor
    delta: torch.Tensor
    moments: torch.Tensor
    shares: torch.Tensor
    bearing: torch.Tensor


def rotate(v, angle):
    """Clockwise rotation of (east, north), also used for (sin, cos) bearings."""
    east, north = v.chunk(2, dim=-3)
    return v * angle.cos() + torch.cat((north, -east), -3) * angle.sin()


def unit(v, fallback):
    norm = v.norm(dim=-3, keepdim=True)
    return torch.where(norm > 1e-4, v / norm.clamp_min(1e-4), fallback)


def masked_weights(scores, valid, dim):
    return scores.float().masked_fill(~valid, -1e9).softmax(dim).masked_fill(~valid, 0)


class PhaseGraph(nn.Module):
    """Keep energy and wind trajectories fixed while evolving separate vector states."""

    loss_settings = dict(large_turn_degrees=30, large_turn_weight=2., current_change_weight=.1,
                         turn_loss_weight=.1, direct_current_weight=.2, direction_weight=.2,
                         dominance_weight=.2, switch_weight=.1)

    def __init__(self, base, coords, history_frames=25):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.leads = base.leads
        lat = torch.as_tensor(coords, dtype=torch.float32)[..., 0].deg2rad()
        self.register_buffer("latitude", lat.sin()[None, None], persistent=False)
        # Shared local encoder. Scores are indexed by forecast lead, not by observation time.
        self.node = nn.Sequential(nn.Conv2d(15, 24, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(24, self.leads + 8, 1))
        self.kind = nn.Parameter(torch.zeros(3, 8, 1, 1))
        age = torch.arange(history_frames + self.leads - 1).float()
        self.age_bias = nn.Parameter((-age / 6).expand(self.leads, 3, -1).clone())
        self.lead = nn.Parameter(torch.randn(self.leads, 8, 1, 1) * .02)
        # Observed history alone sets the absolute reference for each lead.
        self.phase = nn.Conv2d(8 + 3, 4, 1)
        self.current_step = nn.Conv2d(16 + 7, 5, 1)
        self.wave_reference = nn.Conv2d(8, 1, 1)
        self.wave_step = nn.Conv2d(16 + 10, 4, 1)
        self.bulk_gate = nn.Conv2d(8 + 4, 1, 1)
        for head in (self.phase, self.current_step, self.wave_reference, self.wave_step, self.bulk_gate):
            nn.init.normal_(head.weight, std=.005)
            nn.init.zeros_(head.bias)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def encode(self, flow, delta, wave, wind, bulk, valid, predicted):
        b, _, h, w = flow.shape
        raw = torch.cat((torch.cat((flow, delta), 1)[:, None], wave), 1)
        direction = F.normalize(raw[:, :, 2:], dim=2, eps=1e-4)
        context = torch.cat((wind, flow, bulk, self.latitude.expand(b, -1, -1, -1),
                             torch.full_like(flow[:, :1], float(predicted))), 1)
        features = torch.cat((raw, direction, context[:, None].expand(-1, 4, -1, -1, -1),
                              valid[:, :, None]), 2)
        features = features.masked_fill(~self.base.wet, 0)
        encoded = self.node(features.flatten(0, 1)).reshape(b, 4, -1, h, w)
        scores, values = encoded.split((self.leads, 8), 2)
        kinds = self.kind[[0, 1, 2, 2]]
        return NodeFrame(scores, values + kinds, valid)

    def read(self, bank, lead):
        n = len(bank)
        scores = torch.stack([item.scores[:, :, lead] for item in bank], 2)
        bias = self.age_bias[lead, [0, 1, 2, 2], :n].flip(-1)
        valid = torch.stack([item.valid for item in bank], 2)
        weights = masked_weights(scores + bias[None, :, :, None, None], valid, 2)
        context = (weights.unsqueeze(3) * torch.stack([item.values for item in bank], 2)).sum(2)
        return context + self.lead[lead], weights

    def observed_bank(self, states, valid, bulk):
        flow = states[:, :, 1, :2]
        known = valid[:, :, 1, :2].all(2)
        paired = known[:, 1:] & known[:, :-1]
        delta = flow.diff(dim=1).masked_fill(~paired[:, :, None], 0)
        delta = torch.cat((torch.zeros_like(flow[:, :1]), delta), 1)
        wave = states[:, :, 2:]
        mask = torch.cat((known[:, :, None], valid[:, :, 2:, 2:].all(3)), 2)
        frames = tuple(self.encode(flow[:, t], delta[:, t], wave[:, t], states[:, t, 0, :2],
                                   bulk[:, t, 2:], mask[:, t], False) for t in range(states.size(1)))
        return frames, delta, paired, known[:, -1:]

    def current_reference(self, direct, weights, delta, paired, issue, lead):
        # Estimate a local angular velocity using the signed correlation of successive
        # observed increments. In regions with weak support use a latitude-dependent prior.
        prev, nxt = delta[:, 1:-1], delta[:, 2:]
        dot = (prev * nxt).sum(2).sum(1, keepdim=True)
        cross = (prev[:, :, 1] * nxt[:, :, 0] - prev[:, :, 0] * nxt[:, :, 1]).sum(1, keepdim=True)
        power = (prev.norm(dim=2) * nxt.norm(dim=2)).sum(1, keepdim=True)
        lat = self.latitude.expand_as(dot)
        prior = (math.pi / 2) * lat
        strength = torch.hypot(dot, cross) / power.clamp_min(1e-4)
        observed_angle = torch.atan2(cross, dot)
        offset, mix, drift = self.phase(torch.cat((direct, lat, strength, observed_angle), 1)).float().split((1, 1, 2), 1)
        reliability = strength.clamp(0, 1) * (mix + 1).sigmoid()
        gap = observed_angle - prior
        angle = prior + reliability * torch.atan2(gap.sin(), gap.cos()) + .5 * offset.tanh()
        # Align every historical increment to issue time, then integrate the reference
        # analytically for this lead. No predicted increment is used in this branch.
        age = torch.arange(paired.size(1) - 1, -1, -1, device=delta.device)
        aligned = rotate(delta[:, 1:], angle[:, None] * age[None, :, None, None, None])
        weight = weights[:, 1:] * paired
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-6)
        initial = (weight[:, :, None] * aligned).sum(1)
        displacement = sum(rotate(initial, k * angle) for k in range(1, lead + 2))
        reference = issue + displacement + .3 * drift.tanh()
        return reference, angle, paired.any(1, keepdim=True)

    def evolve_current(self, state, direct, context, reference, angle, supported, base_flow, wind):
        fields = torch.cat((direct, context, state.delta, base_flow - state.current, wind,
                            self.latitude.expand_as(angle)), 1)
        turn, decay, gate, drive = self.current_step(fields).float().split((1, 1, 1, 2), 1)
        rotated = rotate(state.delta, angle + .5 * turn.tanh()) * (decay + 2).sigmoid()
        local = state.current + rotated + .15 * drive.tanh()
        candidate = torch.lerp(local, reference, gate.sigmoid())
        return torch.where(supported, candidate, base_flow) * self.base.wet

    def evolve_bearings(self, state, direct, context, history_dir, wave, prior_wave, operator,
                        base_bearing, wind, flow):
        route, scale, _ = operator
        energy = wave[:, :, :1]
        # Reuse the exact frozen edges and source terms. Propagate only the difference
        # in directional moments, leaving partition energy and period unchanged.
        correction = self.base.transport(route, state.moments - prior_wave[:, :, 2:])
        moved = wave[:, :, 2:] + scale * correction
        fallback = base_bearing[:, None].expand_as(moved)
        heading = unit(moved, fallback)
        anchor = unit(history_dir, heading)
        reference_angle = self.wave_reference(direct.flatten(0, 1)).float().unflatten(0, (-1, 3))
        reference = rotate(anchor, math.pi * reference_angle.tanh())
        fraction = energy / energy.sum(1, keepdim=True).clamp_min(1e-6)
        drivers = torch.cat((wind, flow), 1)[:, None].expand(-1, 3, -1, -1, -1)
        fields = torch.cat((direct, context, heading, reference, fraction, state.shares, drivers), 2)
        heads = self.wave_step(fields.flatten(0, 1)).float().unflatten(0, (-1, 3))
        angle, blend, dominance, retain = heads.chunk(4, dim=2)
        local = rotate(heading, math.pi * angle.tanh())
        turn = self.base.signed_turn(local.flatten(0, 1), reference.flatten(0, 1)).unflatten(0, (-1, 3))
        direction = rotate(local, blend.sigmoid() * turn)
        # A competition for the bulk bearing only. No energy is reassigned.
        prior = torch.lerp(fraction, state.shares, retain.sigmoid())
        scores = prior.clamp_min(1e-6).log() + dominance
        shares = masked_weights(scores, energy > 1e-7, 1)
        resultant = (shares * direction).sum(1)
        confidence = resultant.norm(dim=1, keepdim=True)
        switch = (shares - state.shares).abs().sum(1)
        disagreement = (resultant - base_bearing).norm(dim=1, keepdim=True)
        gate_inputs = torch.cat((context.mean(1), confidence, switch, shares[:, 0], disagreement), 1)
        gate = self.bulk_gate(gate_inputs).float().sigmoid() * confidence.clamp_max(1)
        turn = self.base.signed_turn(base_bearing, unit(resultant, base_bearing))
        bearing = rotate(base_bearing, gate * turn)
        return energy * direction, shares, bearing * self.base.wet, direction

    def step(self, bank, obs_count, delta, paired, issue, bearings, state, wave, prior_wave,
             operator, forecast, lead):
        direct, weights = self.read(bank[:obs_count], lead)
        context = self.read(bank, lead)[0] if lead else direct
        ref, angle, supported = self.current_reference(direct[:, 0], weights[:, 0], delta, paired, issue, lead)
        wind = forecast[:, 6:8] / 10
        flow = self.evolve_current(state, direct[:, 0], context[:, 0], ref, angle, supported,
                                   forecast[:, :2], wind)
        history_dir = (weights[:, 1:, :, None] * bearings).sum(2)
        moments, shares, bearing, direction = self.evolve_bearings(
            state, direct[:, 1:], context[:, 1:], history_dir, wave, prior_wave, operator,
            forecast[:, 3:5], wind, flow)
        updated = PhaseState(flow, flow - state.current, moments, shares, bearing)
        return updated, direction, ref

    def forward(self, history, observed, partitions, *, train_aux=False, checkpoint_steps=False):
        def run(fn, *args):
            if checkpoint_steps and torch.is_grad_enabled():
                return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
            return fn(*args)

        with torch.no_grad():
            baseline, waves, trace = self.base(history, observed, partitions, return_trace=True)
            states, valid, bulk, bulk_valid = self.base.history_states(history, observed, partitions)
            physical = baseline * self.base.std[:, None] + self.base.mean[:, None]
            initial = self.base.initial_bulk(states[:, -1], bulk, bulk_valid)
        bank, delta, paired, issue_known = run(self.observed_bank, states, valid, bulk)
        paired = paired & issue_known
        obs_count = len(bank)
        issue = states[:, -1, 1, :2]
        prior = states[:, -1, 2:]
        bearings = F.normalize(states[:, :, 2:, 2:], dim=3, eps=1e-4).transpose(1, 2)
        shares = prior[:, :, :1] / prior[:, :, :1].sum(1, keepdim=True).clamp_min(1e-6)
        state = PhaseState(issue, delta[:, -1], prior[:, :, 2:], shares, initial[:, 1:])
        outputs, directions, fractions, anchors = [], [], [], []
        for lead in range(self.leads):
            wave = waves[:, lead]
            state, direction, ref = run(self.step, bank, obs_count, delta, paired, issue, bearings,
                                        state, wave, prior, trace[lead], physical[:, lead], lead)
            fields = torch.cat((state.current, physical[:, lead, 2:3], state.bearing), 1)
            normalized = ((fields - self.base.mean[:, :5]) / self.base.std[:, :5]) * self.base.wet
            raw = baseline[:, lead]
            outputs.append(torch.cat((normalized[:, :2], raw[:, 2:3], normalized[:, 3:5], raw[:, 5:]), 1))
            if train_aux:
                directions.append(direction)
                fractions.append(state.shares)
                anchors.append(ref)
            if lead + 1 < self.leads:
                updated_wave = torch.cat((wave[:, :, :2], state.moments), 2)
                valid_nodes = torch.cat((self.base.wet.expand(len(issue), -1, -1, -1), wave[:, :, 0] > 1e-7), 1)
                frame = self.encode(state.current, state.delta, updated_wave, physical[:, lead, 6:8] / 10,
                                    state.bearing, valid_nodes, True)
                bank = bank + (frame,)
            prior = wave
        main = torch.stack(outputs, 1)
        if train_aux:
            return main, torch.stack(directions, 1), torch.stack(fractions, 1), torch.stack(anchors, 1)
        return main

    def partition_losses(self, directions, shares, packed):
        """Match the two interchangeable swells by a joint direction/share cost."""
        fields, known = decode_partitions(packed, physical=True)
        energy = fields[..., 0].movedim(-1, 2).square()
        total = energy.sum(2, keepdim=True)
        target_share = energy / total.clamp_min(1e-6)
        present = known[..., 0].all(-1) & (total.squeeze(2) >= .05 ** 2) & self.base.wet
        target_dir = fields[..., 2:4].permute(0, 1, 4, 5, 2, 3)
        reliable = known[..., 2].movedim(-1, 2)
        share = shares.squeeze(3)

        def cost(order):
            chord = (directions - target_dir[:, :, order]).norm(dim=3)
            desired = target_share[:, :, order]
            heading = chord * desired * reliable[:, :, order]
            return heading.sum(2), (share - desired).abs().sum(2) / 2

        d1, s1 = cost([0, 1, 2])
        d2, s2 = cost([0, 2, 1])
        swap = d2 + s2 < d1 + s1
        weight = present * self.base.cell_area
        heading, dominance = ((torch.where(swap, b, a) * weight).sum() / weight.sum().clamp_min(1)
                              for a, b in ((d1, d2), (s1, s2)))
        # The wind-sea share is invariant to permutations of the two swells.
        # Compare consecutive changes to penalize late or missed handovers.
        changes = (share[:, :, 0] - target_share[:, :, 0]).diff(dim=1).abs()
        pairs = (present[:, 1:] & present[:, :-1]) * self.base.cell_area
        switch = (changes * pairs).sum() / pairs.sum().clamp_min(1)
        return heading, dominance, switch

    def objective(self, outputs, target, valid, history, observed, packed):
        settings = self.loss_settings
        pred, directions, shares, anchors = outputs
        mean, std = self.base.mean[:, None], self.base.std[:, None]
        reference = target * std + mean
        physical = pred.float() * std + mean

        def average(error, mask, extra=1.):
            mask = mask & self.base.wet
            weight = mask * self.base.cell_area * extra
            return (error.masked_fill(~mask, 0) * weight).sum() / weight.sum().clamp_min(1)

        flow_valid = valid[:, :, :2].all(2)
        flow_scale = std[:, :, :2].norm().clamp_min(1e-6)
        flow = average((physical[:, :, :2] - reference[:, :, :2]).norm(dim=2), flow_valid) / flow_scale
        known = observed[:, :, :, :2].all(-1)
        supported = known[:, -1] & (known[:, 1:] & known[:, :-1]).any(1)
        direct_mask = flow_valid & supported.unflatten(1, self.base.wet.shape[-2:])[:, None]
        direct = average((anchors - reference[:, :, :2]).norm(dim=2), direct_mask) / flow_scale
        increment = self.base.current_change_loss(pred, target, valid, history, observed)
        shape = self.base.wet.shape[-2:]
        start = history[:, -1, :, 3:5].unflatten(1, shape).movedim(-1, 1)
        start_known = observed[:, -1, :, 3:5].all(-1).unflatten(1, shape)
        issue = start * self.base.std[:, 3:5] + self.base.mean[:, 3:5]
        issue = F.normalize(issue, dim=1, eps=1e-4)
        truth = F.normalize(reference[:, :, 3:5], dim=2, eps=1e-4)
        heading = F.normalize(physical[:, :, 3:5], dim=2, eps=1e-4)
        large = (issue[:, None] * truth).sum(2) < math.cos(math.radians(settings["large_turn_degrees"]))
        bearing = average((heading - truth).norm(dim=2), valid[:, :, 3:5].all(2),
                          1. + (settings["large_turn_weight"] - 1) * (large & start_known[:, None]))
        turn = self.base.turn_loss(pred, target, valid, history, observed)
        partition, dominance, switch = self.partition_losses(directions, shares, packed)
        return (flow + bearing + settings["direct_current_weight"] * direct
                + settings["direction_weight"] * partition + settings["dominance_weight"] * dominance
                + settings["switch_weight"] * switch + settings["current_change_weight"] * increment
                + settings["turn_loss_weight"] * turn)

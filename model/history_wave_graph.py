"""Rolling ocean graph with history-only supervision of outgoing wave routes."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.wave_energy_graph import WaveEnergyGraph


class HistoryWaveGraph(WaveEnergyGraph):
    current_lags = (4, 8, 16)
    window_frames = 4
    supervised_pairs = 4

    def __init__(self, ocean, coords, normalization, leads, width=48):
        super().__init__(ocean, coords, normalization, leads, width)
        if self.window_frames:
            self.predicted = nn.Parameter(torch.randn(self.window_frames, width, 1, 1) * 0.02)
        if self.current_lags:
            self.lag_encoder = nn.Conv2d(4 * len(self.current_lags), width, 1, bias=False)
        self.retention = nn.Conv2d(2 * width + 12, 1, 1)
        self.retention_bias = nn.Parameter(torch.ones(4, 1, 1, 1))
        self.regional = nn.Sequential(nn.Conv2d(width, width, 3, dilation=4, padding=4, groups=width),
                                      nn.SiLU(), nn.Conv2d(width, width, 1))
        self.patch_qkv = nn.Conv2d(width, 3 * 16, 1)
        self.patch_out = nn.Conv2d(16, width, 1)
        self.vector_keys = nn.Conv2d(2 * width, 8, 1, groups=2)
        self.edge_query = nn.Conv2d(width, 8, 1)
        self.edge_gate = nn.Conv2d(width, 2, 1)
        # Wind sea and both swells share the same edge operator, with two gate priors.
        self.edge_bias = nn.Parameter(torch.tensor([[0., -1.], [-1., 0.]]))

    def edge_context(self, features, vectors, samples):
        b, parts, _, h, w = features.shape
        keys = self.vector_keys(vectors.flatten(1, 2)).float()
        keys = F.grid_sample(keys, samples.reshape(b, parts * h, -1, 2),
                             padding_mode="border", align_corners=True)
        keys = keys.reshape(b, 2, 4, parts, h, w, -1).movedim(3, 1)
        flat = features.flatten(0, 1)
        query = self.edge_query(flat).float().reshape(b, parts, 2, 4, h, w, 1)
        gates = self.edge_gate(flat).float().reshape(b, parts, 2, h, w)
        gates = (gates + self.edge_bias[[0, 1, 1], :, None, None]).sigmoid()
        return (((keys * query).sum(3) / 2) * gates.unsqueeze(-1)).sum(2)

    def transport_waves(self, state, features, current):
        wave = state[:, 2:]
        route = self.make_distribution(wave, features[:, 2:], current, vectors=features[:, :2])
        return self.transport(route, wave), route

    def patch_context(self, nodes):
        # Only pool the context branch. Ignore dry patches as keys and as values.
        pool = dict(kernel_size=16, stride=16, ceil_mode=True, count_include_pad=False)
        fraction = F.avg_pool2d(self.wet.float(), **pool)
        pooled = F.avg_pool2d(nodes * self.wet, **pool) / fraction.clamp_min(1e-6)
        q, k, v = self.patch_qkv(pooled).flatten(2).transpose(1, 2).chunk(3, -1)
        mask = fraction.flatten(2) > 0
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask | ~mask.any(-1, keepdim=True))
        attended = attended.transpose(1, 2).reshape(len(nodes), 16, *pooled.shape[-2:])
        context = self.patch_out(attended) * (fraction > 0)
        return F.interpolate(context, size=nodes.shape[-2:], mode="bilinear", align_corners=False)

    def lag_inputs(self, currents):
        if not self.current_lags:
            return None
        empty = torch.zeros_like(currents[-1])
        return torch.cat([currents[-1 - lag] if len(currents) > lag else empty
                          for lag in self.current_lags], 1)

    def assimilate(self, old, frames, valid, bulk, bulk_valid, residual, lags, predicted_count):
        encoded = self.encode_window(frames, valid, bulk, bulk_valid)
        if predicted_count:
            encoded = encoded + self.predicted[-predicted_count:].sum(0) * self.wet
        current = encoded[:, 1] + self.lag_encoder(lags) * self.wet
        encoded = torch.cat((encoded[:, :1], current[:, None], encoded[:, 2:]), 1)
        return self.merge_features(old, encoded, frames[:, -1], residual, valid[:, -1])

    def merge_features(self, old, encoded, state, residual, valid):
        local = encoded.flatten(0, 1)
        features = (local + self.regional(local) + self.patch_context(local)).unflatten(0, (-1, 5))
        inputs = torch.cat((features, state, residual, valid), 2).flatten(0, 1)
        proposal = self.memory(inputs).float().tanh().unflatten(0, (-1, 5))
        if old is None:
            return proposal * self.wet
        gate = self.retention(torch.cat((inputs, old.flatten(0, 1)), 1)).float().unflatten(0, (-1, 5))
        keep = (gate + self.retention_bias[[0, 1, 2, 3, 3]]).sigmoid()
        return (keep * old + (1 - keep) * proposal) * self.wet

    @torch.no_grad()
    def match_cost(self, before, after, known, flow, destination):
        # Each candidate is checked against the observed next historical frame.
        b, parts, _, h, w = after.shape
        grid = (destination / self.half_extent - 1).reshape(b * parts, h, -1, 2)
        fields = torch.cat((after, flow[:, None].expand(-1, parts, -1, -1, -1), known.float()), 2)
        sampled = F.grid_sample(fields.flatten(0, 1), grid, align_corners=True)
        sampled = sampled.reshape(b, parts, 7, h, w, -1)
        energy, period, sine, cosine, u, v, support = sampled.unbind(2)
        hs = 4 * energy.clamp_min(0).sqrt()
        period = (10 * period / energy.clamp_min(1e-5)).clamp(2, 18)
        direction = F.normalize(torch.stack((sine, cosine), -1), dim=-1, eps=1e-5)
        start = before[:, :, 0, ..., None]
        delta_h = hs - 4 * start.sqrt()
        delta_t = period - 10 * before[:, :, 1, ..., None] / start.clamp_min(1e-5)
        origin = F.normalize(before[:, :, 2:4], dim=2, eps=1e-5).movedim(2, -1).unsqueeze(-2)
        angle_cost = (1 - (origin * direction).sum(-1)).clamp_min(0)
        velocity = torch.stack((u, v), -1) - direction * (9.81 / (4 * math.pi)) * period[..., None]
        # Follow the observed arrival velocity back to the donor, in grid cells.
        cycle = destination - self.cells[..., None, :] - velocity * (10_800 * self.pixels_per_metre.unsqueeze(-2))
        cost = delta_h.abs() / 0.5 + delta_t.abs() / 2 + 4 * angle_cost + 0.25 * cycle.square().sum(-1)
        return cost.masked_fill((support < 0.999) | (hs < 0.2), torch.inf)

    def route_loss(self, frames, valid, candidates):
        destination, legal, logits = candidates
        with torch.no_grad():
            before, after = frames[:, -2, 2:], frames[:, -1, 2:]
            source = valid[:, -2, 2:].all(2) & (before[:, :, 0] >= 0.2 ** 2 / 16)
            known = valid[:, -1, 2:].all(2, keepdim=True) & valid[:, -1, 1:2, :2].all(2, keepdim=True)
            flow = frames[:, -1, 1, :2]
            cost = self.match_cost(before, after, known, flow, destination)
            # Swell rank can change between observations.
            other = self.match_cost(before[:, 1:], after[:, 1:].flip(1), known[:, 1:].flip(1),
                                    flow, destination[:, 1:])
            cost = torch.cat((cost[:, :1], torch.minimum(cost[:, 1:], other)), 1)
            usable = legal & cost.isfinite() & source[..., None]
            cost = cost.masked_fill(~usable, torch.inf)
            best = cost.amin(-1)
            teacher = (-cost).masked_fill(~usable, -1e6).softmax(-1)
            confidence = (-best).exp() * (usable.sum(-1) > 1)
        student = logits.masked_fill(~usable, -1e6).log_softmax(-1)
        kl = (teacher * (teacher.clamp_min(1e-12).log() - student)).sum(-1)
        return (kl * confidence).sum() / confidence.sum().clamp_min(1)

    def ingest(self, features, frames, valid, bulk, bulk_valid, residual, lags, predicted_count, bank):
        updated = self.assimilate(features, frames, valid, bulk, bulk_valid, residual, lags, predicted_count)
        return updated, bank, None

    def observe(self, features, frames, valid, bulk, bulk_valid, lags, supervise, bank):
        prev = frames[:, -2]
        flow = prev[:, 1, :2]
        vectors = self.make_route(prev, features, flow, slice(0, 2), valid=valid[:, -2, :, :1])
        wave = prev[:, 2:]
        route, candidates = self.make_distribution(wave, features[:, 2:], flow, vectors=features[:, :2],
                                                   return_candidates=True)
        loss = self.route_loss(frames, valid, candidates) if supervise else frames.new_zeros(())
        carried = torch.cat((self.transport(vectors, prev[:, :2]), self.transport(route, wave)), 1)
        residual = (frames[:, -1] - carried).masked_fill(~valid[:, -1], 0)
        update = self.ingest(features, frames, valid, bulk, bulk_valid, residual, lags, 0, bank)
        return (*update, loss)

    def forward(self, history, observed, partitions, *, train_aux=False, return_trace=False, checkpoint_steps=False):
        def run(fn, *args):
            if checkpoint_steps and torch.is_grad_enabled():
                return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
            return fn(*args)

        states, valid, bulk, bulk_valid = self.history_states(history, observed, partitions)
        currents = []
        if self.current_lags:
            currents = list(torch.cat((states[:, :, 1, :2], valid[:, :, 1, :2]), 2).unbind(1))
        features, bank, change = run(self.ingest, None, states[:, :1], valid[:, :1], bulk[:, 0],
                                     bulk_valid[:, 0], torch.zeros_like(states[:, 0]),
                                     self.lag_inputs(currents[:1]), 0, None)
        history_loss = route_loss = states.new_zeros(())
        steps = states.size(1)
        # With a temporal bank each token is appended once. Only the latest pair
        # is needed to compute the new token's difference and transport residual.
        raw_frames = self.window_frames or 2
        for t in range(1, steps):
            if train_aux and t == steps - 1:
                prediction, _, _ = run(self.advance, states[:, t - 1], features, change)
                error = (prediction - states[:, t]).abs().masked_fill(~valid[:, t], 0)
                history_loss = error.sum() / valid[:, t].sum().clamp_min(1)
            window = slice(max(0, t + 1 - raw_frames), t + 1)
            features, bank, change, loss = run(
                self.observe, features, states[:, window], valid[:, window], bulk[:, t], bulk_valid[:, t],
                self.lag_inputs(currents[:t + 1]), train_aux and t >= steps - self.supervised_pairs, bank)
            route_loss = route_loss + loss

        state = states[:, -1]
        bulk_state = self.initial_bulk(state, bulk, bulk_valid)
        frames, masks = states[:, -raw_frames:], valid[:, -raw_frames:]
        forecast, waves, trace = [], [], []
        for lead in range(1, self.leads + 1):
            future, residual, operators = run(self.advance, state, features, change)
            bulk_state = self.advance_bulk(bulk_state, future[:, 2:], state[:, 2:], features,
                                           wave_residual=residual[:, 2:])
            forecast.append(self.decode(future, bulk_state))
            waves.append(future[:, 2:])
            if return_trace:
                trace.append(operators)
            if lead < self.leads:
                energy = future[:, 2:, 0].sum(1, keepdim=True)
                moments = torch.cat((energy, energy * bulk_state), 1)
                vector_mask = self.wet[:, None].expand(len(state), 2, 2, -1, -1)
                wave_mask = self.wet[:, None].expand(len(state), 3, 4, -1, -1)
                future_mask = torch.cat((F.pad(vector_mask, (0, 0, 0, 0, 0, 2)), wave_mask), 1)
                frames = torch.cat((frames[:, 1 - raw_frames:], future[:, None]), 1)
                masks = torch.cat((masks[:, 1 - raw_frames:], future_mask[:, None]), 1)
                if self.current_lags:
                    currents.append(torch.cat((future[:, 1, :2], vector_mask[:, 1]), 1))
                features, bank, change = run(
                    self.ingest, features, frames, masks, moments, self.wet.expand_as(moments),
                    residual, self.lag_inputs(currents), lead, bank)
            state = future

        main = torch.stack(forecast, 1)
        if return_trace:
            return main, torch.stack(waves, 1), trace
        if train_aux:
            return main, torch.stack(waves, 1), history_loss, route_loss / max(1, min(steps - 1, self.supervised_pairs))
        return main

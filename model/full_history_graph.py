"""Causal full-history node attention and rotating current increments."""

import math
from typing import NamedTuple

import torch
from torch import nn

from model.history_wave_graph import HistoryWaveGraph


class TemporalBank(NamedTuple):
    total: torch.Tensor
    count: torch.Tensor
    tokens: tuple
    available: tuple


class FullHistoryGraph(HistoryWaveGraph):
    # The bank replaces both the finite window and the hand-picked current lags.
    window_frames = None
    current_lags = ()
    # Real and clockwise coefficients from training-only 3 h increment statistics.
    rotation_prior = (0.58381165, 0.69978349)
    max_gain = 1.1

    def __init__(self, ocean, coords, normalization, leads, width=48, history_frames=25):
        super().__init__(ocean, coords, normalization, leads, width)
        self.supervised_pairs = history_frames - 1
        # Seven four-channel descriptors, bulk moments and validity, source flag.
        self.frame = nn.Sequential(nn.Conv2d(37, width, 1), nn.SiLU())
        self.to_token = nn.Conv2d(width, 12, 1)
        self.to_query = nn.Conv2d(width, 4, 1)
        self.readout = nn.Conv2d(8, width, 1, bias=False)
        self.spatial = nn.Conv2d(width, width, 3, padding=1)
        self.lag_bias = nn.Parameter(torch.zeros(leads, 4, history_frames + leads - 1))
        self.prediction_bias = nn.Parameter(torch.full((4,), -1.))
        # Encoded flow, relative wind stress, bulk wave moments, previous change and mask.
        self.flow_update = nn.Conv2d(width + 9, 5, 1)
        nn.init.zeros_(self.flow_update.weight)
        nn.init.zeros_(self.flow_update.bias)
        with torch.no_grad():
            self.flow_update.bias[2] = -4.
        a, b = self.rotation_prior
        self.initial_angle = math.atan2(b, a)
        gain = math.hypot(a, b)
        self.initial_gain_logit = math.log(gain / (self.max_gain - gain))

    def read_history(self, local, bank, predicted_count):
        # One query per node. No spatial all-pairs or time-by-time attention matrix.
        n = len(bank.tokens)
        b, fields, _, h, w = local.shape
        keys, values = torch.stack(bank.tokens, dim=2).split((4, 8), dim=3)
        query = self.to_query(local.flatten(0, 1)).reshape(b, fields, 1, 4, h, w)
        scores = (query * keys).sum(3).float() / 2
        kinds = [0, 1, 2, 3, 3]
        bias = self.lag_bias[predicted_count, kinds, :n].flip(-1)
        is_prediction = torch.arange(n, device=local.device) >= n - predicted_count
        bias = bias + self.prediction_bias[kinds, None] * is_prediction
        scores = scores + bias[None, :, :, None, None]
        known = torch.stack(bank.available, dim=2)
        weights = scores.masked_fill(~known, -1e9).softmax(2).masked_fill(~known, 0)
        context = (weights.to(values.dtype).unsqueeze(3) * values).sum(2)
        return self.readout(context.flatten(0, 1)).reshape_as(local)

    def ingest(self, features, frames, valid, bulk, bulk_valid, residual, lags, predicted_count, bank):
        state, mask = frames[:, -1], valid[:, -1]
        raw = state.masked_fill(~mask, 0)
        if bank is None:
            total, count = raw, mask.float()
            diff = torch.zeros_like(raw)
            paired = torch.zeros_like(mask)
            tokens, available = (), ()
        else:
            total, count = bank.total + raw, bank.count + mask
            paired = mask & valid[:, -2]
            diff = (raw - frames[:, -2]).masked_fill(~paired, 0)
            tokens, available = bank.tokens, bank.available
        n = len(tokens) + 1
        if n > self.lag_bias.size(-1):
            raise ValueError("History exceeds the configured temporal bank size.")
        prefix = total / count.clamp_min(1)
        source = torch.full_like(bulk[:, :1], float(predicted_count > 0))
        context = torch.cat((bulk.masked_fill(~bulk_valid, 0), bulk_valid, source), 1)
        inputs = torch.cat((raw, prefix, diff, residual.masked_fill(~mask, 0), mask, paired, count / n,
                            context[:, None].expand(-1, 5, -1, -1, -1)), 2)
        local = self.frame(inputs.flatten(0, 1)).unflatten(0, (-1, 5))
        local = (local + self.field[[0, 1, 2, 3, 3]]) * self.wet
        token = self.to_token(local.flatten(0, 1)).unflatten(0, (-1, 5))
        # Appending without mutation keeps earlier checkpoint prefixes unchanged.
        bank = TemporalBank(total, count, tokens + (token,), available + (mask.any(2),))
        attended = local + self.read_history(local, bank, predicted_count)
        encoded = self.spatial(attended.flatten(0, 1)).unflatten(0, (-1, 5)) * self.wet
        updated = self.merge_features(features, encoded, raw, residual, mask)
        known = paired[:, 1, :2].all(1, keepdim=True)
        return updated, bank, (diff[:, 1, :2].masked_fill(~known, 0), known)

    def advance_current(self, state, features, carried, stress, current_change):
        delta, known = current_change
        flow = state[:, 1, :2]
        waves = state[:, 2:].sum(1)
        inputs = torch.cat((features[:, 1], stress, waves, delta, known), 1)
        angle, gain, mix, forcing = self.flow_update(inputs).float().split((1, 1, 1, 2), 1)
        angle = self.initial_angle + math.pi * angle.tanh()
        gain = self.max_gain * (self.initial_gain_logit + gain).sigmoid()
        east, north = delta.chunk(2, 1)
        clockwise = torch.cat((north, -east), 1)
        rotated = gain * (angle.cos() * delta + angle.sin() * clockwise)
        transport = mix.sigmoid() * (carried[:, 1, :2] - flow)
        return flow + rotated * known + transport + 0.15 * forcing.tanh()

    def current_change_loss(self, pred, target, valid, history, observed):
        """Supervise physical 3 h changes, excluding missing endpoints and weak directions."""
        shape = self.wet.shape[-2:]
        issue = history[:, -1, :, :2].unflatten(1, shape).movedim(-1, 1)
        known = observed[:, -1, :, :2].unflatten(1, shape).movedim(-1, 1)
        supported = torch.cat((known[:, None], valid[:, :, :2]), 1).all(2) & self.wet
        paired = supported[:, 1:] & supported[:, :-1]
        scale = self.std[:, None, :2]

        def change(sequence):
            values = torch.cat((issue[:, None], sequence[:, :, :2].float()), 1)
            return (values.diff(dim=1) * scale).masked_fill(~paired[:, :, None], 0)

        forecast, truth = change(pred), change(target)
        strength = truth.norm(dim=2)
        magnitude = forecast.norm(dim=2)
        amplitude = (magnitude - strength).abs() / 0.1
        # Weight direction smoothly near calm water, where a bearing is unreliable.
        cosine = (forecast * truth).sum(2) / (strength * magnitude.clamp_min(0.005)).clamp_min(1e-6)
        direction = (1 - cosine.clamp(-1, 1)) * (strength / 0.1).clamp_max(1)
        direction = direction.masked_fill(strength < 0.01, 0)
        weights = paired * self.cell_area
        return ((amplitude + direction) * weights).sum() / weights.sum().clamp_min(1)

"""Tide-conditioned forecasts and supervised wind–tide interactions."""

import torch
from torch import nn
from torch.nn import functional as F

from model.local_spacetime_attention import LocalSpacetimeAttention, NEIGHBOR_OFFSETS, grid_regions, wet_neighbors


def latest_current(history, observed):
    """Gather the last jointly observed u,v vector in each cell (B,T,2,Y,X)."""
    valid = (observed & history.isfinite()).all(dim=2, keepdim=True)
    times = torch.arange(history.size(1), device=history.device).view(1, -1, 1, 1, 1)
    latest = torch.where(valid, times, -1).amax(dim=1, keepdim=True)
    index = latest.clamp_min(0).expand(-1, -1, 2, -1, -1)
    return history.gather(1, index).masked_fill(latest < 0, 0), latest >= 0


class SpaceTimeBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.spatial = nn.Conv3d(width, width, (1, 3, 3), padding=(0, 1, 1))
        self.temporal = nn.Conv3d(width, width, (3, 1, 1), dilation=(dilation, 1, 1),
                                  padding=(2 * dilation, 0, 0))

    def forward(self, x, ocean):
        spatial = F.silu(self.spatial(x)).masked_fill(~ocean, 0)
        temporal = self.temporal(spatial)[:, :, :x.size(2)]
        return (x + F.silu(temporal)).masked_fill(~ocean, 0)


class CrossAttentionBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.feed_forward = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                          nn.SiLU(), nn.Linear(2 * width, width))

    def forward(self, query, context, future_mask):
        context = self.context_norm(context)
        updated, _ = self.attention(self.query_norm(query), context, context,
                                    attn_mask=future_mask, need_weights=False)
        query = query + updated
        return query + self.feed_forward(query)


class ForcingBranch(nn.Module):
    def __init__(self, width, heads, layers, dropout):
        super().__init__()
        self.spatial = nn.Conv2d(2, width, 3, padding=1)
        self.blocks = nn.ModuleList(CrossAttentionBlock(width, heads, dropout) for _ in range(layers))

    def forward(self, query, forcing, lead_embedding, future_mask, ocean):
        batch, leads, _, height, width = forcing.shape
        forcing = forcing.masked_fill(~ocean, 0)
        context = self.spatial(forcing.flatten(0, 1)).reshape(batch, leads, -1, height, width)
        context = context.permute(0, 3, 4, 1, 2).reshape_as(query)
        context = context + lead_embedding.to(context.dtype)
        for block in self.blocks:
            query = block(query, context, future_mask)
        return query


class OceanNeighborAttention(nn.Module):
    """Attend from each wet cell to its immediate, water-connected neighbors."""

    def __init__(self, ocean, width, dropout):
        super().__init__()
        self.heads = 4
        if width % self.heads:
            raise ValueError("Ocean neighbor attention requires width divisible by four.")
        self.head_dim = width // self.heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

        wet_nodes, _, neighbors = wet_neighbors(ocean, NEIGHBOR_OFFSETS)
        isolated = (neighbors < 0).all(dim=1, keepdim=True)
        self.register_buffer("wet_nodes", wet_nodes, persistent=False)
        self.register_buffer("neighbors", neighbors.clamp_min(0), persistent=False)
        # Keep softmax defined for isolated cells, then discard their entire update.
        self.register_buffer("padding", (neighbors < 0) & ~isolated, persistent=False)
        self.register_buffer("isolated", isolated, persistent=False)
        self.offset_bias = nn.Parameter(torch.zeros(neighbors.size(1), self.heads))

    def forward(self, encoded):
        grid = encoded.flatten(2).transpose(1, 2)
        nodes = grid.index_select(1, self.wet_nodes)
        query, key, value = self.qkv(self.norm(nodes)).unflatten(-1, (3, self.heads, self.head_dim)).unbind(2)

        indices = self.neighbors.flatten()
        key = key.index_select(1, indices).unflatten(1, self.neighbors.shape)
        logits = torch.einsum("bnhd,bnkhd->bnkh", query, key) * self.head_dim ** -0.5
        logits = logits + self.offset_bias.to(logits.dtype)
        weights = logits.masked_fill(self.padding.unsqueeze(-1), -torch.inf).softmax(dim=2)
        value = value.index_select(1, indices).unflatten(1, self.neighbors.shape)
        update = torch.einsum("bnkh,bnkhd->bnhd", self.dropout(weights), value).flatten(2)
        update = self.output(update).masked_fill(self.isolated, 0)
        return grid.index_add(1, self.wet_nodes, update.to(grid.dtype)).transpose(1, 2).reshape_as(encoded)


class CrossModalHistoryAttention(nn.Module):
    """Add a shared historical context from surface current, waves, and wind."""

    def __init__(self, frames, width, dropout):
        super().__init__()
        self.encoders = nn.ModuleList(nn.Linear(frames * channels, width) for channels in (2, 4, 2))
        self.query_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, num_heads=4, dropout=dropout, batch_first=True)

    def forward(self, encoded, history, observed):
        fields = history.permute(0, 3, 4, 1, 2).flatten(0, 2)
        available = observed.permute(0, 3, 4, 1, 2).flatten(0, 2)
        tokens = torch.stack([encoder(values.flatten(1)) for encoder, values in
                              zip(self.encoders, fields.split((2, 4, 2), dim=-1))], dim=1)
        present = torch.stack([mask.any(dim=(1, 2)) for mask in available.split((2, 4, 2), dim=-1)], dim=1)
        no_history = ~present.any(dim=1, keepdim=True)
        # Keep attention defined for empty positions, then drop their entire update.
        padding = ~present & ~no_history
        points = encoded.permute(0, 2, 3, 1)
        query = self.query_norm(points.flatten(0, 2).unsqueeze(1))
        context = self.context_norm(tokens)
        update, _ = self.attention(query, context, context, key_padding_mask=padding, need_weights=False)
        update = update.squeeze(1).masked_fill(no_history, 0).reshape_as(points)
        return encoded + update.permute(0, 3, 1, 2)


class LeadCurrentAttention(nn.Module):
    """Use a separate query at each forecast lead to read individual historical frames."""

    def __init__(self, ocean, width, leads, frames, wind_frames, dropout, regional):
        super().__init__()
        if not 1 <= wind_frames <= frames:
            raise ValueError("The current attention wind window must fit within the history.")
        self.frames = frames
        self.wind_frames = wind_frames
        self.leads = leads

        attention_width = 32
        self.current_input = nn.Linear(4, attention_width)
        self.wind_input = nn.Linear(4, attention_width)
        self.query_input = nn.Linear(width, attention_width)
        self.lead_embedding = nn.Parameter(torch.randn(leads, attention_width) * 0.02)
        self.history_embedding = nn.Parameter(torch.randn(frames + wind_frames, attention_width) * 0.02)
        self.query_norm = nn.LayerNorm(attention_width)
        self.history_norm = nn.LayerNorm(attention_width)
        self.attention = nn.MultiheadAttention(attention_width, 4, dropout=dropout, batch_first=True)
        self.readout = nn.Linear(attention_width, 2)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

        wet = ocean.flatten().nonzero(as_tuple=True)[0]
        self.register_buffer("wet", wet, persistent=False)
        self.region_embedding = None
        if regional:
            region, count = grid_regions(wet, *ocean.shape)
            self.register_buffer("region", region, persistent=False)
            self.region_embedding = nn.Embedding.from_pretrained(
                torch.zeros(count, attention_width), freeze=False)

    def forward(self, encoded, history, observed):
        if history.size(1) != self.frames:
            raise ValueError("Current attention requires the configured number of historical frames.")

        def frame_tokens(field, available, projection):
            field = field.flatten(-2).index_select(-1, self.wet).permute(0, 3, 1, 2)
            available = available.flatten(-2).index_select(-1, self.wet).permute(0, 3, 1, 2)
            available = available & field.isfinite()
            values = field.masked_fill(~available, 0)
            return projection(torch.cat((values, available.to(values.dtype)), dim=-1)), available.any(dim=-1)

        current, current_valid = frame_tokens(history[:, :, :2], observed[:, :, :2], self.current_input)
        wind, wind_valid = frame_tokens(history[:, -self.wind_frames:, 6:], observed[:, -self.wind_frames:, 6:],
                                       self.wind_input)
        context = torch.cat((current, wind), dim=2).flatten(0, 1)
        context = self.history_norm(context + self.history_embedding.to(context.dtype))
        present = torch.cat((current_valid, wind_valid), dim=2).flatten(0, 1)
        empty = ~present.any(dim=1, keepdim=True)
        padding = ~present & ~empty

        batch, _, height, width = encoded.shape
        points = encoded.flatten(2).index_select(2, self.wet).transpose(1, 2)
        query = self.query_input(points)
        if self.region_embedding is not None:
            query = query + self.region_embedding(self.region).to(query.dtype)
        query = query.flatten(0, 1)[:, None] + self.lead_embedding.to(query.dtype)
        attended, _ = self.attention(self.query_norm(query), context, context,
                                     key_padding_mask=padding, need_weights=False)
        correction = self.readout(attended).masked_fill(empty[:, :, None], 0)
        correction = correction.reshape(batch, self.wet.numel(), self.leads, 2)
        grid = correction.new_zeros(batch, height * width, self.leads, 2).index_copy(1, self.wet, correction)
        return grid.reshape(batch, height, width, self.leads, 2).permute(0, 3, 4, 1, 2)


class TideConditionedForecast(nn.Module):
    """Predict physical fields on a regular grid with optional station observations."""

    def __init__(self, ocean_mask, normalization, leads=8, width=64, heads=4, layers=3, rank=8,
                 history_attention_frames=None, dropout=0.0, residual_current=False,
                 ocean_neighbor_attention=False, current_attention_window=None, regional_current_attention=False,
                 local_spacetime_frames=None, recompute_local_attention=True):
        super().__init__()
        self.residual_current = residual_current
        if leads < 1 or width < 1 or heads < 1 or width % heads or layers < 1 or rank < 1:
            raise ValueError("Invalid forecast length, attention dimensions, or interaction rank.")
        mask = torch.as_tensor(ocean_mask, dtype=torch.bool)
        if mask.ndim != 2 or not mask.any():
            raise ValueError("A two-dimensional ocean mask with at least one wet point is required.")
        self.height, self.grid_width = mask.shape
        self.leads = leads
        self.register_buffer("ocean", mask.view(1, 1, 1, *mask.shape), persistent=False)
        self.register_buffer("future_mask", torch.ones(leads, leads, dtype=torch.bool).triu(1), persistent=False)

        mean, std = (torch.as_tensor(array, dtype=torch.float32).flatten() for array in normalization)
        if (mean.shape != (8,) or std.shape != (8,) or not mean.isfinite().all()
                or not std.isfinite().all() or (std <= 0).any()):
            raise ValueError("Expected finite means and positive scales for the eight historical fields.")
        variance_scale = (mean[2].square() + std[2].square()).clamp_min(1e-6) / 16
        ocean_mean = torch.cat((mean[:2], mean[2:3].square() / 16, mean[3:6], mean.new_zeros(1)))
        ocean_scale = torch.cat((std[:2], variance_scale.view(1), std[3:6], std.new_ones(1)))
        self.register_buffer("ocean_mean", ocean_mean, persistent=False)
        self.register_buffer("ocean_scale", ocean_scale, persistent=False)
        self.register_buffer("wind_mean", mean[6:].view(1, 1, 2, 1, 1), persistent=False)
        self.register_buffer("wind_scale", std[6:].view(1, 1, 2, 1, 1), persistent=False)

        self.input = nn.Conv3d(10, width, 1)
        self.encoder = nn.ModuleList(SpaceTimeBlock(width, dilation) for dilation in (1, 2, 4, 8))
        self.wind_head = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                       nn.Conv2d(width, 2 * leads, 1))
        self.lead_embedding = nn.Parameter(torch.randn(leads, width) * 0.02)
        self.wind_branch = ForcingBranch(width, heads, layers, dropout)
        self.tide_branch = ForcingBranch(width, heads, layers, dropout)
        self.history_effect = nn.Conv2d(width, 7 * leads, 1)
        self.wind_effect = nn.Linear(width, 7)
        self.tide_effect = nn.Linear(width, 7)
        self.wind_factors = nn.Linear(width, rank)
        self.tide_factors = nn.Linear(width, rank)
        self.interaction_effect = nn.Linear(rank, 7, bias=False)
        self.history_attention_frames = history_attention_frames
        self.history_attention = None
        if history_attention_frames is not None:
            if history_attention_frames < 1 or width % 4:
                raise ValueError("Historical cross-modal attention requires positive frames and width divisible by four.")
            self.history_attention = CrossModalHistoryAttention(history_attention_frames, width, dropout)
        self.neighbor_attention = OceanNeighborAttention(mask, width, dropout) if ocean_neighbor_attention else None
        self.current_attention = None
        self.local_attention = None
        if local_spacetime_frames is not None:
            if current_attention_window is not None:
                raise ValueError("Local spatiotemporal attention replaces the current-only history readout.")
            self.local_attention = LocalSpacetimeAttention(mask, width, local_spacetime_frames, leads, dropout,
                                                            recompute=recompute_local_attention)
        if current_attention_window is not None:
            frames, wind_frames = current_attention_window
            self.current_attention = LeadCurrentAttention(mask, width, leads, frames, wind_frames, dropout,
                                                          regional_current_attention)

    def encode_history(self, history, water_level=None, water_observed=None, history_observed=None,
                       *, history_context=None):
        # History is normalized (B,T,8,Y,X). Gauge values and their masks use (B,T,1,Y,X).
        if self.history_attention is not None and history.size(1) != self.history_attention_frames:
            raise ValueError("Historical cross-modal attention requires the configured number of input frames.")
        if self.history_attention is not None or self.current_attention is not None or self.local_attention is not None:
            known = history.isfinite() & self.ocean
            if history_observed is not None:
                if history_observed.shape != history.shape:
                    raise ValueError("The historical observation mask must align with all eight input fields.")
                known &= history_observed.bool()
            history = history.masked_fill(~known, 0)
        if (water_level is None) != (water_observed is None):
            raise ValueError("Gauge levels and their observation mask must be supplied together.")
        if water_level is None:
            water_level = torch.zeros_like(history[:, :, :1])
            water_observed = torch.zeros_like(water_level, dtype=torch.bool)
        elif water_level.shape != history[:, :, :1].shape or water_observed.shape != water_level.shape:
            raise ValueError("Gauge levels and masks must align with the historical grid and times.")
        water_observed = water_observed.bool() & torch.isfinite(water_level)
        water_level = water_level.masked_fill(~water_observed, 0)
        inputs = torch.cat((history, water_level, water_observed.to(history.dtype)), dim=2)
        inputs = inputs.transpose(1, 2).masked_fill(~self.ocean, 0)
        encoded = self.input(inputs).masked_fill(~self.ocean, 0)
        for block in self.encoder:
            encoded = block(encoded, self.ocean)
        encoded = encoded[:, :, -1]
        if history_context is not None:
            encoded = (encoded + history_context.to(encoded.dtype)).masked_fill(~self.ocean[:, 0], 0)
        if self.neighbor_attention is not None:
            encoded = self.neighbor_attention(encoded)
        if self.history_attention is not None:
            encoded = self.history_attention(encoded, history, known)
        return encoded

    def queries(self, history):
        points = history.permute(0, 2, 3, 1).flatten(0, 2)
        return points[:, None] + self.lead_embedding.to(points.dtype)

    def grid(self, points, batch):
        return points.reshape(batch, self.height, self.grid_width, self.leads, -1).permute(0, 3, 4, 1, 2)

    def wind_context(self, query, wind):
        normalized = (wind - self.wind_mean) / self.wind_scale
        return self.wind_branch(query, normalized, self.lead_embedding, self.future_mask, self.ocean)

    def tide_context(self, query, tide):
        return self.tide_branch(query, tide, self.lead_embedding, self.future_mask, self.ocean)

    def forecast_ocean(self, history, wind, tide):
        # Wind is m/s. Tide's channels are elevation (m) and its tendency (m/h).
        batch = history.size(0)
        query = self.queries(history)
        wind_context = self.wind_context(query, wind)
        base = self.history_effect(history).unflatten(1, (self.leads, 7))
        contribution = self.wind_effect(wind_context)
        if tide is not None:
            tide_context = self.tide_context(query, tide)
            products = self.wind_factors(wind_context) * self.tide_factors(tide_context)
            contribution = contribution + self.tide_effect(tide_context) + self.interaction_effect(products)
        values = (base + self.grid(contribution, batch)).float()
        values = values * self.ocean_scale.view(1, 1, -1, 1, 1) + self.ocean_mean.view(1, 1, -1, 1, 1)
        values = values.masked_fill(~self.ocean, 0)
        forecasts = {"flow": values[:, :, :2], "wave": values[:, :, 2:6]}
        if tide is not None:
            residual = values[:, :, 6:]
            forecasts["water_level_residual"] = residual
            forecasts["water_level"] = (residual + tide[:, :, :1]).masked_fill(~self.ocean, 0)
        return forecasts

    def forward(self, history, tide, water_level=None, water_observed=None, history_observed=None,
                *, history_context=None):
        encoded = self.encode_history(history, water_level, water_observed, history_observed,
                                      history_context=history_context)
        wind = self.wind_head(encoded).unflatten(1, (self.leads, 2)).float()
        if self.local_attention is not None:
            observed = history.isfinite() if history_observed is None else history_observed.bool()
            flow_update, wave_update, wind_update = self.local_attention(encoded, history, observed)
            wind = wind + wind_update.float()
        wind = (wind * self.wind_scale + self.wind_mean).masked_fill(~self.ocean, 0)
        forecasts = self.forecast_ocean(encoded, wind, tide)
        if self.local_attention is not None:
            forecasts["flow"] = forecasts["flow"] + flow_update.float() * self.ocean_scale[:2].view(1, 1, 2, 1, 1)
            forecasts["wave"] = forecasts["wave"] + wave_update.float() * self.ocean_scale[2:6].view(1, 1, 4, 1, 1)
        if self.residual_current:
            current = history[:, :, :2]
            observed = self.ocean if history_observed is None else history_observed[:, :, :2] & self.ocean
            anchor, _ = latest_current(current, observed)
            # forecast_ocean already adds the physical mean; shift it to the last observed vector.
            forecasts["flow"] = forecasts["flow"] + anchor.float() * self.ocean_scale[:2].view(1, 1, 2, 1, 1)
        if self.current_attention is not None:
            observed = history.isfinite() if history_observed is None else history_observed.bool()
            correction = self.current_attention(encoded, history, observed)
            forecasts["flow"] = forecasts["flow"] + correction.float() * self.ocean_scale[:2].view(1, 1, 2, 1, 1)
        return {"wind": wind, **forecasts}

    def interaction_contrast(self, encoded, winds, tides):
        """Exact four-case difference with common history and reference-first forcings."""
        query = self.queries(encoded)
        wind_0, wind_1 = (self.wind_factors(self.wind_context(query, wind)) for wind in winds)
        tide_0, tide_1 = (self.tide_factors(self.tide_context(query, tide)) for tide in tides)
        products = (wind_1.float() - wind_0.float()) * (tide_1.float() - tide_0.float())
        contrast = self.grid(self.interaction_effect(products), encoded.size(0)).float()
        contrast = (contrast * self.ocean_scale.view(1, 1, -1, 1, 1)).masked_fill(~self.ocean, 0)
        return {"wave_variance": contrast[:, :, 2:3], "water_level": contrast[:, :, 6:]}


def interaction_loss(predicted, simulated, wet, scales):
    """Balanced, masked L1 supervision in wave variance and water-level units."""
    losses = []
    for field in ("wave_variance", "water_level"):
        actual = simulated[field].float()
        wet_points = wet.unsqueeze(2) if wet.ndim == actual.ndim - 1 else wet
        valid = wet_points.bool() & torch.isfinite(actual)
        error = (predicted[field].float() - actual.masked_fill(~valid, 0)).abs()
        losses.append(error.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1) / scales[field])
    return torch.stack(losses).mean()


class HistoricalTideForecast(nn.Module):
    """Train available historical fields when gauge and astronomical-tide labels are absent."""

    def __init__(self, grid_mask, normalization, predict_len, history_attention_frames=None, dropout=0.0,
                 residual_current=False, ocean_neighbor_attention=False, current_attention_window=None,
                 regional_current_attention=False, local_spacetime_frames=None, recompute_local_attention=True):
        super().__init__()
        self.network = TideConditionedForecast(grid_mask, normalization, leads=predict_len,
                                               history_attention_frames=history_attention_frames, dropout=dropout,
                                               residual_current=residual_current,
                                               ocean_neighbor_attention=ocean_neighbor_attention,
                                               current_attention_window=current_attention_window,
                                               regional_current_attention=regional_current_attention,
                                               local_spacetime_frames=local_spacetime_frames,
                                               recompute_local_attention=recompute_local_attention)
        for tide_only in (self.network.tide_branch, self.network.tide_effect,
                          self.network.wind_factors, self.network.tide_factors, self.network.interaction_effect):
            tide_only.requires_grad_(False)
        mean, std = (torch.as_tensor(array, dtype=torch.float32).flatten() for array in normalization)
        self.register_buffer("mean", mean.view(1, 1, 8, 1, 1), persistent=False)
        self.register_buffer("std", std.view(1, 1, 8, 1, 1), persistent=False)

    def grad_state_dict(self):
        return {n: p.detach() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable_checkpoint(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        expected = self.grad_state_dict()
        if not isinstance(state, dict):
            raise ValueError("Expected a trainable-parameter checkpoint.")
        missing = sorted(expected.keys() - state.keys())
        extra = sorted(state.keys() - expected.keys())
        mismatched = sorted(
            key for key in expected.keys() & state.keys()
            if not isinstance(state[key], torch.Tensor) or state[key].shape != expected[key].shape
        )
        if missing or extra or mismatched:
            raise ValueError(f"Incompatible checkpoint: missing={missing}, extra={extra}, shape/type={mismatched}")
        self.load_state_dict(state, strict=False)

    def forward(self, flat_history, timestamp, prompt_prefix, mask, *, history_context=None):
        batch, nodes, _ = flat_history.shape
        size = (self.network.height, self.network.grid_width)
        history = flat_history.unflatten(-1, (-1, 8)).transpose(1, 2).masked_fill(~mask, 0)
        history = history.transpose(2, 3).reshape(batch, -1, 8, *size)
        observed = mask.transpose(2, 3).reshape_as(history)
        forecasts = self.network(history, tide=None, history_observed=observed, history_context=history_context)
        wave = forecasts["wave"]
        scale = self.network.ocean_scale[2]
        positive_variance = F.softplus(wave[:, :, :1] / scale, beta=12) * scale
        height = 4 * (positive_variance + 1e-8).sqrt()
        wave = torch.cat((height, wave[:, :, 1:]), dim=2)
        values = (torch.cat((forecasts["flow"], wave, forecasts["wind"]), dim=2) - self.mean) / self.std
        result = {name: field.flatten(-2).permute(0, 3, 1, 2).reshape(batch, nodes, -1)
                  for name, field in zip(("flow", "wave", "wind"), values.split((2, 4, 2), dim=2))}
        return result, [], {}

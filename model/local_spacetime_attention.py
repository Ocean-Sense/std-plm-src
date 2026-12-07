"""Lead-specific attention over local histories of current, waves, and wind."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


NEIGHBOR_OFFSETS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
FIELD_WIDTHS = (2, 4, 2)


def wet_neighbors(ocean, offsets):
    """Return wet indices and neighbor tables with and without water connectivity."""
    wet = ocean.flatten().nonzero(as_tuple=True)[0]
    lookup = torch.full(ocean.shape, -1, dtype=torch.long, device=ocean.device)
    lookup.flatten()[wet] = torch.arange(wet.numel(), device=ocean.device)
    padded = F.pad(lookup, (1, 1, 1, 1), value=-1)
    rows = wet // ocean.size(1) + 1
    cols = wet % ocean.size(1) + 1
    nearby, connected = [], []
    for dy, dx in offsets:
        adjacent = padded[rows + dy, cols + dx]
        nearby.append(adjacent)
        if dy and dx:
            route = (padded[rows + dy, cols] >= 0) | (padded[rows, cols + dx] >= 0)
            adjacent = adjacent.masked_fill(~route, -1)
        connected.append(adjacent)
    return wet, torch.stack(nearby, dim=1), torch.stack(connected, dim=1)


def grid_regions(wet, height, width):
    # 24 cells per side gives six-degree regions on the quarter-degree grid.
    tile = 24
    rows, cols = (height + tile - 1) // tile, (width + tile - 1) // tile
    region = (wet // width // tile) * cols + wet % width // tile
    return region, rows * cols


class LocalSpacetimeAttention(nn.Module):
    """Share historical K/V projections across three independent forecast readouts."""

    def __init__(self, ocean, width, frames, leads, dropout, recompute=True):
        super().__init__()
        if frames < 1:
            raise ValueError("Local spatiotemporal attention needs at least one historical frame.")
        self.frames = frames
        self.leads = leads
        self.heads = 4
        token_width = 32
        self.head_width = token_width // self.heads
        self.dropout = dropout
        self.recompute = recompute
        self.inputs = nn.ModuleList(nn.Linear(2 * channels, token_width) for channels in FIELD_WIDTHS)
        self.modality = nn.Parameter(torch.randn(3, token_width) * 0.02)
        self.age = nn.Parameter(torch.randn(frames, token_width) * 0.02)
        self.lead = nn.Parameter(torch.randn(leads, token_width) * 0.02)
        self.history_norm = nn.LayerNorm(token_width)
        self.query_norm = nn.LayerNorm(token_width)
        self.key_value = nn.Linear(token_width, 2 * token_width)
        self.query = nn.Linear(width, token_width)
        self.readouts = nn.ModuleList(nn.Linear(token_width, channels) for channels in FIELD_WIDTHS)
        for readout in self.readouts:
            nn.init.zeros_(readout.weight)
            nn.init.zeros_(readout.bias)

        offsets = ((0, 0), *NEIGHBOR_OFFSETS)
        self.offset_bias = nn.Parameter(torch.zeros(self.heads, 3, len(offsets)))
        self.distance_bias = nn.Parameter(torch.zeros(self.heads, 3, 1))
        self.time_bias = nn.Parameter(torch.zeros(self.heads, 3, leads, frames))
        self.register_buffer("distance", torch.tensor(offsets, device=ocean.device).float().norm(dim=1),
                             persistent=False)

        wet, nearby, connected = wet_neighbors(ocean, offsets)
        height, grid_width = ocean.shape
        # Gather each tile's unique sources once, including its one-cell halo. This
        # bounds dense attention activations and avoids full-grid scatter per tile.
        tile = 32
        tile_cols = (grid_width + tile - 1) // tile
        tiles = (wet // grid_width // tile) * tile_cols + wet % grid_width // tile
        order = tiles.argsort(stable=True)
        self.target_sizes = tiles[order].unique_consecutive(return_counts=True)[1].tolist()
        self.register_buffer("wet", wet, persistent=False)
        self.register_buffer("targets", wet[order], persistent=False)
        region, count = grid_regions(wet[order], height, grid_width)
        self.register_buffer("region", region, persistent=False)
        self.region_embedding = nn.Embedding.from_pretrained(torch.zeros(count, token_width), freeze=False)
        allowed = torch.stack((connected >= 0, connected >= 0, nearby >= 0), dim=1)
        self.register_buffer("allowed", allowed[order], persistent=False)
        sources, local = [], []
        for neighbors in nearby[order].split(self.target_sizes):
            source, index = neighbors.clamp_min(0).unique(return_inverse=True)
            sources.append(source)
            local.append(index.reshape_as(neighbors))
        self.source_sizes = [source.numel() for source in sources]
        self.register_buffer("sources", torch.cat(sources), persistent=False)
        self.register_buffer("local", torch.cat(local), persistent=False)

    def _attend_tile(self, query, kv, present, neighbors, allowed, bias):
        batch, points = query.shape[:2]
        slots = neighbors.numel() // points
        gathered = kv.index_select(1, neighbors.flatten()).reshape(batch, points, slots * 3 * self.frames, -1)
        key, value = gathered.flatten(0, 1).unflatten(-1, (2, self.heads, self.head_width)).unbind(-3)
        query = query.reshape(batch * points, 3 * self.leads, self.heads, self.head_width).transpose(1, 2)
        valid = present.index_select(1, neighbors.flatten()).reshape(batch, points, slots, -1)
        valid = (valid.unsqueeze(2) & allowed[None, :, :, :, None]).flatten(-2).flatten(0, 1)
        empty = ~valid.any(dim=-1, keepdim=True)
        padding = (~valid & ~empty).repeat_interleave(self.leads, dim=1)
        # The fused CUDA kernel requires an aligned mask row stride, even when
        # the number of real tokens (675 for 25 frames) is not a multiple of eight.
        tokens = bias.size(-1)
        pad = (-tokens) % 8 if query.is_cuda else 0
        bias = bias.to(query.dtype)
        if pad:
            bias = F.pad(bias, (0, pad))
            padding = F.pad(padding, (0, pad), value=True)
        mask = bias.unsqueeze(0).masked_fill(padding.unsqueeze(1), -torch.inf)[..., :tokens]
        context = F.scaled_dot_product_attention(query, key.transpose(1, 2), value.transpose(1, 2),
                                                 attn_mask=mask, dropout_p=self.dropout if self.training else 0)
        context = context.transpose(1, 2).reshape(batch * points, 3, self.leads, -1)
        output = [head(context[:, i]).masked_fill(empty[:, i, :, None], 0)
                  for i, head in enumerate(self.readouts)]
        return torch.cat(output, dim=-1).reshape(batch, points, self.leads, sum(FIELD_WIDTHS))

    def forward(self, encoded, history, observed):
        if history.size(1) != self.frames or observed.shape != history.shape:
            raise ValueError("Local spatiotemporal attention needs aligned history and observation masks.")
        batch, _, height, width = encoded.shape
        values = history.flatten(-2).index_select(-1, self.wet).permute(0, 3, 1, 2)
        valid = observed.flatten(-2).index_select(-1, self.wet).permute(0, 3, 1, 2) & values.isfinite()
        features = [project(torch.cat((field.masked_fill(~mask, 0), mask.to(field.dtype)), dim=-1))
                    for project, field, mask in zip(self.inputs, values.split(FIELD_WIDTHS, dim=-1),
                                                    valid.split(FIELD_WIDTHS, dim=-1))]
        tokens = torch.stack(features, dim=2)
        position = self.modality[:, None] + self.age
        tokens = self.history_norm(tokens + position.to(tokens.dtype)).flatten(2, 3)
        present = torch.stack([mask.any(dim=-1) for mask in valid.split(FIELD_WIDTHS, dim=-1)], dim=2)
        present = present.flatten(2, 3).index_select(1, self.sources)
        kv = self.key_value(tokens).index_select(1, self.sources)

        points = encoded.flatten(2).index_select(2, self.targets).transpose(1, 2)
        query = self.query(points)
        query_position = (self.modality[:, None] + self.lead)[None] + self.region_embedding(self.region)[:, None, None]
        query = self.query_norm(query[:, :, None, None] + query_position.to(query.dtype)).to(kv.dtype)
        space_bias = self.offset_bias + self.distance_bias * self.distance
        bias = space_bias[:, :, None, :, None] + self.time_bias.repeat(1, 1, 1, 3).unsqueeze(-2)
        bias = bias.reshape(self.heads, 3 * self.leads, -1)

        output = []
        for tile in zip(query.split(self.target_sizes, dim=1), kv.split(self.source_sizes, dim=1),
                        present.split(self.source_sizes, dim=1), self.local.split(self.target_sizes),
                        self.allowed.split(self.target_sizes)):
            if self.recompute and self.training and torch.is_grad_enabled():
                update = checkpoint(self._attend_tile, *tile, bias, use_reentrant=False,
                                    preserve_rng_state=self.dropout > 0)
            else:
                update = self._attend_tile(*tile, bias)
            output.append(update)
        correction = torch.cat(output, dim=1)
        grid = correction.new_zeros(batch, height * width, self.leads, sum(FIELD_WIDTHS))
        grid = grid.index_copy(1, self.targets, correction)
        grid = grid.reshape(batch, height, width, self.leads, -1).permute(0, 3, 4, 1, 2)
        return grid.split(FIELD_WIDTHS, dim=2)

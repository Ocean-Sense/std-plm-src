"""Multiscale, lead-conditioned trajectory graph on the native ocean grid."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.coupled_trajectory_graph import CoupledTrajectoryGraph, attention


def run(recompute, fn, *args):
    if recompute and torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
    return fn(*args)


def pool_nodes(x, wet, scale):
    """Pool space only. Keep one feature map per variable and forecast lead."""
    b, h, w, k, t, c = x.shape
    pool = dict(kernel_size=scale, stride=scale, ceil_mode=True, count_include_pad=False)
    support = F.avg_pool2d(wet.float()[None, None, ..., 0], **pool)
    features = (x * wet.view(1, h, w, 1, 1, 1)).reshape(b, h, w, -1).permute(0, 3, 1, 2)
    y = F.avg_pool2d(features, **pool) / support.to(x.dtype).clamp_min(1e-5)
    return y.permute(0, 2, 3, 1).reshape(b, *y.shape[-2:], k, t, c), support > 0


def planar(x):
    b, h, w, k, t, c = x.shape
    return x.permute(0, 3, 4, 5, 1, 2).reshape(b*k*t, c, h, w)


def lookup(source, support, grid, scale):
    """Sample the requested rows, preserving pixel centers and excluding dry sources."""
    b, rows, w, k, t, _ = grid.shape
    h0, w0 = source.shape[-2:]
    # grid is in native pixel units; pooled cell centers are at (j+.5)*scale-.5.
    coords = (grid + .5) * grid.new_tensor([2/(scale*w0), 2/(scale*h0)]) - 1
    coords = coords.permute(0, 3, 4, 1, 2, 5).reshape(b*k*t, rows, w, 2)
    def read(x):
        return F.grid_sample(x.float(), coords, align_corners=False).reshape(
            b, k, t, -1, rows, w).permute(0, 4, 5, 1, 2, 3)
    fraction = read(support.expand(b*k*t, 1, h0, w0))
    return (read(source) / fraction.clamp_min(.5)).to(source.dtype), fraction > .5


class RegionalEdges(nn.Module):
    """Factor the edge into source-field/time weights and a target-specific spatial lookup."""

    def __init__(self, global_context):
        super().__init__()
        self.mix = nn.Linear(16, 48)
        self.neighbors = nn.Conv2d(16, 16, 3, padding=1, groups=16)
        self.spatial = nn.Linear(16, 48) if global_context else None

    def forward(self, x, support):
        b, h, w, k, t, c = x.shape
        mask = support.view(1, h, w, 1, 1, 1)
        local = self.neighbors(planar(x)).reshape(b, k, t, c, h, w).permute(0, 4, 5, 1, 2, 3)
        if self.spatial is not None:
            # Each (field, lead) has a separate global attention map.
            tokens = x.permute(0, 3, 4, 1, 2, 5).reshape(b*k*t, 1, h*w, c)
            q, key, v = self.spatial(tokens).chunk(3, -1)
            ok = support.flatten(2)
            context = F.scaled_dot_product_attention(q, key, v, attn_mask=ok | ~ok.any(-1, keepdim=True))
            local = local + context.reshape(b, k, t, h, w, c).permute(0, 3, 4, 1, 2, 5)
        nodes = x + local
        # At each source location the target variable/lead queries all 6 x 8
        # possible senders. Moving this mixture is equivalent to applying the
        # spatial interpolation weights to the incoming edges at each corner.
        qkv = self.mix(nodes).reshape(b*h*w, k*t, 3*c)
        cross = attention(*qkv.chunk(3, -1)).reshape_as(x)
        return planar((nodes + cross) * mask).contiguous()


class MultiscaleBlock(nn.Module):
    def __init__(self, width, leads):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.payload = nn.Linear(width, 16)
        self.issue = nn.Linear(4, 16)
        self.routes = nn.Linear(width, 10)  # three xy offsets and four selection logits
        self.medium = RegionalEdges(False)
        self.large = RegionalEdges(True)
        self.local = nn.Conv2d(16, 16, 3, padding=1, groups=16)
        self.exchange = nn.Linear(32, 48)
        self.update = nn.Sequential(nn.Linear(width + 32, width), nn.SiLU(), nn.Linear(width, width))
        # Native path covers one three-hour step. Longer edges span larger regions.
        lead = torch.arange(1, leads+1, dtype=torch.float32) / leads
        self.register_buffer("radius", torch.stack((lead*0+6, 4+12*lead, 8+32*lead), -1)[..., None])
        nn.init.normal_(self.routes.weight, std=.02)
        nn.init.zeros_(self.routes.bias)

    def project(self, state, memory):
        return self.payload(self.norm(state + memory).to(state.dtype))

    def rows(self, state, memory, own, nearby, previous, mid, large, grid, wet, mid_ok, large_ok, active):
        b, rows, w, k, t, _ = state.shape
        x = self.norm(state + memory).to(state.dtype)
        raw = self.routes(x).float()
        # A smooth, bounded mapping with a slower approach to saturation than tanh.
        offsets = raw[..., :6].reshape(b, rows, w, k, t, 3, 2)
        offsets = offsets * torch.rsqrt(1 + offsets.square()) * self.radius
        native, middle, remote = (grid + offsets).unbind(-2)
        previous_msg, ok1 = lookup(previous, wet, native, 1)
        medium_msg, ok2 = lookup(mid, mid_ok, middle, 4)
        large_msg, ok3 = lookup(large, large_ok, remote, 16)
        mask = torch.cat((torch.ones_like(ok1), ok1, ok2, ok3), -1)
        weights = raw[..., 6:].masked_fill(~mask, -1e8).softmax(-1).to(own.dtype)
        a, b1, c, d = weights.split(1, -1)
        msg = a*own + b1*previous_msg + c*medium_msg + d*large_msg
        qkv = self.exchange(torch.cat((own, msg), -1)).reshape(-1, k*t, 48)
        cross = attention(*qkv.chunk(3, -1)).reshape_as(own)
        update = self.update(torch.cat((x, msg + nearby, cross), -1))
        return (state + update.to(state.dtype)) * active, native[..., :3, :, :].detach().contiguous()

    def forward(self, state, memory, issue, grid, wet, recompute, tile):
        b, h, w, k, t, _ = state.shape
        values = torch.cat([run(recompute, self.project, a, m) for a, m in
                            zip(state.split(tile, 1), memory.split(tile, 1))], 1)
        values = values * wet.view(1, h, w, 1, 1, 1)
        mid, mid_ok = pool_nodes(values, wet, 4)
        large, large_ok = pool_nodes(values, wet, 16)
        mid = run(recompute, self.medium, mid, mid_ok)
        large = run(recompute, self.large, large, large_ok)
        nearby = self.local(planar(values)).reshape(b, k, t, 16, h, w).permute(0, 4, 5, 1, 2, 3)
        first = self.issue(issue).unsqueeze(-2) * wet.view(1, h, w, 1, 1, 1)
        previous = planar(torch.cat((first, values[..., :-1, :]), -2)).contiguous()
        results, routes = [], []
        for start in range(0, h, tile):
            sl = slice(start, start+tile)
            active = wet[sl].view(1, -1, w, 1, 1, 1)
            y, edges = run(recompute, self.rows, state[:, sl], memory[:, sl], values[:, sl],
                           nearby[:, sl], previous, mid, large, grid[sl, :, None, None, None, :],
                           wet[..., 0][None, None], mid_ok, large_ok, active)
            results.append(y)
            routes.append(edges)
        return torch.cat(results, 1), torch.cat(routes, 1)


class MultiscaleTrajectoryGraph(CoupledTrajectoryGraph):
    """Four joint updates with native, 4x and 16x field- and lead-specific edges."""

    aligned_weight = .1

    def __init__(self, ocean, coords, normalization, leads=8, history_frames=25, width=64, layers=4, tile=50):
        super().__init__(ocean, coords, normalization, leads, history_frames, width, layers=0)
        del self.regional, self.region_out
        self.blocks = nn.ModuleList(MultiscaleBlock(width, leads) for _ in range(layers))
        if tile < 1 or layers < 1:
            raise ValueError("Positive tile size and at least one graph update required.")
        self.tile = tile
        h, w = self.wet.shape[:2]
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        self.register_buffer("cells", torch.stack((xx, yy), -1).float())

    def forward(self, history, observed, partitions, *, train_aux=False, checkpoint_steps=False):
        x, valid = self.observations(history, observed, partitions)
        # Split along fields only. Each chunk retains all 25 observed times and all ocean cells.
        memory = torch.cat([run(checkpoint_steps, self.memory, x[:, j:j+2], valid[:, j:j+2],
                                j, x[:, 1:2]) for j in range(0, 6, 2)], 3)
        issue = x[:, :, -1].permute(0, 2, 3, 1, 4)
        state = memory
        for layer in self.blocks:
            state, path = run(checkpoint_steps, layer, state, memory, issue, self.cells, self.wet,
                              checkpoint_steps, self.tile)
        main, parts = run(checkpoint_steps, self.decode, state, x, valid)
        return (main, parts, path) if train_aux else main

    def aligned_loss(self, pred, target, valid, history, observed, path):
        """Compare changes following the same one-step routes, in physical units.

        Sampling the previous prediction error gives the exact difference between the
        predicted and reference aligned innovations. Freeze the grid in this loss so
        moving an edge into a masked region cannot reduce the objective by itself.
        """
        b, t, _, h, w = pred.shape
        issue = history[:, -1].reshape(b, 1, h, w, 8)
        issue_ok = observed[:, -1].reshape_as(issue)
        ok = torch.cat((issue_ok, valid.movedim(2, -1)), 1) & self.wet
        def fields(seq):
            raw = torch.cat((issue, seq.movedim(2, -1)), 1).float() * self.std + self.mean
            wind, flow = raw[..., 6:8], raw[..., :2]
            energy = (raw[..., 2:3] / 4).square()
            return torch.cat((wind, flow, energy), -1)

        error = fields(pred) - fields(target)
        error = error / torch.cat((self.std[6:8], self.std[:2], (self.std[2:3]/4).square())).clamp_min(1e-5)
        numerators = []
        for j, (field, channels) in enumerate(((slice(0, 2), slice(6, 8)), (slice(2, 4), slice(0, 2)),
                                                   (slice(4, 5), slice(2, 3)))):
            known = ok[..., channels].all(-1)
            before = error[:, :-1, ..., field].masked_fill(~known[:, :-1, ..., None], 0)
            grid = path[..., j, :, :].detach().permute(0, 3, 1, 2, 4) * self.pixel - 1
            def sample_previous(value):
                z = value.flatten(0, 1).permute(0, 3, 1, 2).float()
                y = F.grid_sample(z, grid.flatten(0, 1), align_corners=True)
                return y.permute(0, 2, 3, 1).reshape_as(value)
            strength = sample_previous(known[:, :-1, ..., None].float())
            moved = sample_previous(before) / strength.clamp_min(.5)
            residual = error[:, 1:, ..., field] - moved
            keep = known[:, 1:] & (strength[..., 0] > .5)
            weight = self.area * keep
            penalty = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none").mean(-1)
            numerators.append((penalty.masked_fill(~keep, 0) * weight).sum() / weight.sum().clamp_min(1))
        return torch.stack(numerators).mean()

    def objective(self, outputs, target, valid, history, observed, packed):
        main = super().objective(outputs[:2], target, valid, history, observed, packed)
        aligned = self.aligned_loss(outputs[0], target, valid, history, observed, outputs[2])
        return main + self.aligned_weight * aligned


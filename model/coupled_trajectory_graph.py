"""Joint future trajectory inference from the native grid. No frozen forecast inputs."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.wave_partitions import decode_partitions


def sample(field, grid):
    """Bilinear sparse edges. Coordinates and interpolation stay in float32."""
    h, w, c = field.shape[-3:]
    result = F.grid_sample(field.reshape(-1, h, w, c).permute(0, 3, 1, 2).float(),
                           grid.reshape(-1, h, w, 2).float(), align_corners=True)
    return result.permute(0, 2, 3, 1).reshape(*grid.shape[:-1], c)


def masked_sample(field, valid, grid):
    support = sample(valid.float(), grid)
    usable = support > .5
    values = sample(field.masked_fill(~valid, 0), grid) / support.clamp_min(.5)
    return values.masked_fill(~usable, 0), usable


def attention(q, k, v):
    # One sequence per grid point. Each future node sees all six fields at all leads.
    n, c = q.shape[-2:]
    def flatten(x):
        return x.reshape(-1, 1, n, c)
    return F.scaled_dot_product_attention(flatten(q), flatten(k), flatten(v)).reshape_as(q)


class FutureBlock(nn.Module):
    """Sample a learned upstream location, then exchange messages across fields and leads."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.route = nn.Linear(width, 2)
        self.payload = nn.Linear(width, 16)
        self.qkv = nn.Linear(width + 16, 48)
        self.update = nn.Sequential(nn.Linear(width + 32, width), nn.SiLU(), nn.Linear(width, width))
        self.local = nn.Conv2d(16, 16, 3, padding=1, groups=16)

    def forward(self, state, history, origin, step, wet):
        b, h, w, k, leads, width = state.shape
        x = self.norm(state + history)
        offset = self.route(x).float().tanh().permute(0, 3, 4, 1, 2, 5)
        path = origin + offset * step
        payload = self.payload(x).permute(0, 3, 4, 1, 2, 5)
        mask = wet.expand(b, k, leads, h, w, 1)
        moved, _ = masked_sample(payload, mask, path)
        local = self.local(payload.reshape(-1, h, w, 16).permute(0, 3, 1, 2))
        spatial = moved.to(x.dtype) + local.permute(0, 2, 3, 1).reshape_as(payload)
        spatial = spatial.permute(0, 3, 4, 1, 2, 5)
        qkv = self.qkv(torch.cat((x, spatial), -1)).reshape(b*h*w, k*leads, 48)
        message = attention(*qkv.chunk(3, -1)).reshape(b, h, w, k, leads, 16)
        dx = self.update(torch.cat((x, spatial, message), -1))
        return (state + dx.to(state.dtype)) * wet.view(1, h, w, 1, 1, 1)


class CoupledTrajectoryGraph(nn.Module):
    """Node order: wind, current, total sea, wind sea, two interchangeable swells."""

    def __init__(self, ocean, coords, normalization, leads=8, history_frames=25, width=64, layers=4):
        super().__init__()
        self.width, self.leads, self.frames = width, leads, history_frames
        wet = torch.as_tensor(ocean, dtype=torch.bool)
        h, w = wet.shape
        lat, lon = torch.as_tensor(coords, dtype=torch.float32).unbind(-1)
        self.register_buffer("wet", wet[..., None])
        self.register_buffer("area", lat.deg2rad().cos() * wet)
        self.register_buffer("geo", torch.stack((lat / 50, (lon - 140) / 40), -1))
        self.register_buffer("mean", torch.as_tensor(normalization[0]).float().reshape(8))
        self.register_buffer("std", torch.as_tensor(normalization[1]).float().reshape(8))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        self.register_buffer("grid", torch.stack((xx, yy), -1))
        pixel = torch.tensor([2 / (w-1), 2 / (h-1)])
        self.register_buffer("pixel", pixel)
        spacing = torch.stack(((lon[0, 1]-lon[0, 0]) * lat.deg2rad().cos(),
                               (lat[1, 0]-lat[0, 0]).expand_as(lat)), -1)
        self.register_buffer("drift", pixel * (10800 / 111195) / spacing)
        self.register_buffer("kinds", torch.tensor([0, 1, 2, 3, 4, 4]))
        self.kind = nn.Parameter(.1 * torch.randn(5, 16))
        self.lag = nn.Parameter(.1 * torch.randn(history_frames, 16))
        self.lead = nn.Parameter(.1 * torch.randn(leads, width))
        self.motion = nn.Sequential(nn.Linear(4 + 4 + 4 + 16, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.motion[-1].bias)
        nn.init.normal_(self.motion[-1].weight, std=.01)
        self.encode = nn.Sequential(nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 16))
        self.key = nn.Linear(16, 16)
        self.query = nn.Linear(width + 16, 16)
        self.readout = nn.Linear(16 + 16 + 4 + 2, width)
        self.regional = nn.Linear(width, 48)
        self.region_out = nn.Linear(16, width)
        self.blocks = nn.ModuleList(FutureBlock(width) for _ in range(layers))
        self.final = nn.LayerNorm(width)
        self.wind = nn.Linear(width, 2)
        self.current = nn.Linear(width, 4)
        self.bulk = nn.Linear(width, 4)
        self.partition = nn.Linear(width, 4)
        for head in (self.wind, self.current, self.bulk, self.partition):
            nn.init.normal_(head.weight, std=.01)
            nn.init.zeros_(head.bias)

    def observations(self, history, observed, partitions):
        b, t = history.shape[:2]
        h, w = self.wet.shape[:2]
        if t != self.frames:
            raise ValueError("History length does not match the trajectory bank.")
        raw = history.view(b, t, h, w, 8).float() * self.std + self.mean
        ok = observed.view_as(raw) & self.wet
        raw = raw.masked_fill(~ok, 0)
        parts, known = decode_partitions(partitions, physical=True)
        # Canonicalize each unordered swell pair by period, height and circular bearing.
        # The ordering is only for history differencing. The loss is permutation invariant.
        sw = partitions[..., 1:, :].long()
        key = (sw[..., 1] * 65536 + sw[..., 0]) * 65536 + sw[..., 2]
        flip = (key[..., 0] < key[..., 1])[..., None, None]
        def order(a):
            return torch.cat((a[..., :1, :], torch.where(flip, a[..., 1:, :].flip(-2), a[..., 1:, :])), -2)
        parts, known = order(parts), order(known)
        bulk = raw[..., [2, 5, 3, 4]].unsqueeze(-2)
        waves = torch.cat((bulk, parts), -2) / raw.new_tensor([2., 6., 1., 1.])
        vector = torch.stack((raw[..., 6:8] / 10, raw[..., :2] / .4), -2)
        vector_ok = torch.stack((ok[..., 6:8], ok[..., :2]), -2)
        states = torch.cat((F.pad(vector, (0, 2)), waves), -2)
        valid = torch.cat((F.pad(vector_ok, (0, 2)), ok[..., [2, 5, 3, 4]].unsqueeze(-2), known), -2)
        valid = valid & self.wet.unsqueeze(-2)
        return tuple(a.permute(0, 4, 1, 2, 3, 5).contiguous() for a in (states.masked_fill(~valid, 0), valid))

    def paths(self, x, valid, diff, first=0, current=None):
        """Compose the 24 learned backward maps, without using forecast labels."""
        b, k, t, h, w, _ = x.shape
        kind = self.kind[self.kinds[first:first+k]][None, :, None, None, None].expand(b, k, t-1, h, w, -1)
        inp = torch.cat((x[:, :, 1:], diff, valid[:, :, 1:], kind), -1)
        residual = self.motion(inp).float().tanh() * (3 * self.pixel)
        flow = (x[:, 1:2] if current is None else current)[:, :, 1:, ..., :2] * .4
        # A node chunk still uses the same observed flow and global field identities.
        velocity = []
        for j in range(k):
            field = x[:, j:j+1, 1:]
            if first+j == 0:
                velocity.append(-field[..., :2] * 5)
            elif first+j == 1:
                velocity.append(-flow)
            else:
                velocity.append(field[..., 2:] * field[..., 1:2] * (6 * 9.81 / (4 * math.pi)) - flow)
        prior = torch.cat(velocity, 1) * self.drift
        offset = (prior + residual) * self.wet
        pos = self.grid.expand(b, k, h, w, 2)
        live = self.wet.expand(b, k, h, w, 1)
        positions, supports = [pos], [live]
        for shift in reversed(offset.unbind(2)):
            delta = sample(shift, pos)
            mid = sample(self.wet.float().expand_as(live), pos + delta * .5)
            pos = pos + delta
            live = live & (mid > .5) & (sample(self.wet.float().expand_as(live), pos) > .5)
            positions.append(pos)
            supports.append(live)
        return self.grid + offset, torch.stack(positions[::-1], 2), torch.stack(supports[::-1], 2)

    def memory(self, x, valid, first=0, current=None):
        # Local changes and one-step transport residuals are different features.
        b, k, t, h, w, _ = x.shape
        paired = valid[:, :, 1:] & valid[:, :, :-1]
        diff = x.diff(dim=2).masked_fill(~paired, 0)
        one, path, live = self.paths(x, valid, diff, first, current)
        moved, support = masked_sample(x[:, :, :-1], valid[:, :, :-1], one)
        innovation = (x[:, :, 1:] - moved).masked_fill(~(support & valid[:, :, 1:]), 0)
        traced, available = masked_sample(x, valid, path)
        available = available & live
        prefix = x.cumsum(2) / valid.float().cumsum(2).clamp_min(1)
        zero = torch.zeros_like(x[:, :, :1])
        data = torch.cat((x, prefix, torch.cat((zero, diff), 2), torch.cat((zero, innovation), 2),
                          traced.masked_fill(~available, 0), valid, available,
                          torch.cat((zero, paired), 2)), -1)
        token = self.encode(data)
        tag = self.kind[self.kinds[first:first+k]][None, :, None, None, None] + self.lag[None, None, :, None, None]
        token = (token + tag.to(token.dtype)).permute(0, 3, 4, 1, 2, 5)
        latest = token[..., -1:, :].expand(-1, -1, -1, -1, self.leads, -1)
        leads = self.lead.expand(b, h, w, k, -1, -1)
        query = self.query(torch.cat((latest, leads.to(latest.dtype)), -1))
        score = (query @ self.key(token).transpose(-1, -2)).float() / 4
        known = (valid | available).any(-1).permute(0, 3, 4, 1, 2).unsqueeze(-2)
        weights = score.masked_fill(~known, -1e6).softmax(-1).masked_fill(~known, 0)
        read = weights.to(token.dtype) @ token
        issue = x[:, :, -1].permute(0, 2, 3, 1, 4).unsqueeze(-2).expand(b, h, w, k, self.leads, 4)
        geo = self.geo.view(1, h, w, 1, 1, 2).expand(b, h, w, k, self.leads, 2)
        state = self.readout(torch.cat((read, latest, issue.to(read.dtype), geo.to(read.dtype)), -1))
        return (state + self.lead.to(state.dtype)) * self.wet.view(1, h, w, 1, 1, 1)

    def regional_context(self, history):
        # Only the long-range context is pooled. Native resolution edges stay intact.
        b, h, w, k, leads, c = history.shape
        x = history.mean((3, 4)).permute(0, 3, 1, 2)
        pool = dict(kernel_size=16, stride=16, ceil_mode=True, count_include_pad=False)
        fraction = F.avg_pool2d(self.wet.float().permute(2, 0, 1)[None], **pool)
        coarse = F.avg_pool2d(x.float(), **pool) / fraction.clamp_min(1e-6)
        q, key, value = self.regional(coarse.flatten(2).transpose(1, 2)).chunk(3, -1)
        mask = fraction.flatten(2) > 0
        att = F.scaled_dot_product_attention(q, key, value, attn_mask=mask | ~mask.any(-1, keepdim=True))
        field = self.region_out(att).transpose(1, 2).reshape_as(coarse) * (fraction > 0)
        up = F.interpolate(field, size=(h, w), mode="bilinear", align_corners=False)
        return up.permute(0, 2, 3, 1).view(b, h, w, 1, 1, c) * self.wet.view(1, h, w, 1, 1, 1)

    def decode(self, state, inputs, valid):
        z = self.final(state).permute(0, 4, 3, 1, 2, 5)
        last = inputs[:, :, -1].unsqueeze(1)
        wind = (last[:, :, 0, ..., :2] + self.wind(z[:, :, 0]).float()) * 10
        # Complex gain on the observed increment, plus an independent vector innovation.
        delta = inputs[:, 1, -1, ..., :2] - inputs[:, 1, -2, ..., :2]
        delta = delta * valid[:, 1, -2:, ..., :2].all(1)
        rot = torch.stack((-delta[..., 1], delta[..., 0]), -1)
        a, b, drive = self.current(z[:, :, 1]).float().split((1, 1, 2), -1)
        flow = (last[:, :, 1, ..., :2] + a * delta[:, None] + b * rot[:, None] + drive) * .4

        change = torch.cat((self.bulk(z[:, :, 2:3]), self.partition(z[:, :, 3:])), 2).float()
        fields = last[:, :, 2:] + change
        energy = (fields[..., :1] / 2).square()
        height = 4 * (energy + 1e-8).sqrt()
        period = F.softplus(6 * fields[..., 1:2], beta=2)
        heading = F.normalize(fields[..., 2:], dim=-1, eps=1e-4)
        waves = torch.cat((height, period, heading), -1)
        main = torch.cat((flow, height[:, :, 0], heading[:, :, 0], period[:, :, 0], wind), -1)
        out = ((main - self.mean) / self.std) * self.wet
        return out.movedim(-1, 2), waves[:, :, 1:].movedim(2, 4)

    def forward(self, history, observed, partitions, *, train_aux=False, checkpoint_steps=False):
        def run(fn, *args):
            if checkpoint_steps and torch.is_grad_enabled():
                return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
            return fn(*args)
        x, valid = self.observations(history, observed, partitions)
        memory = run(self.memory, x, valid)
        context = self.regional_context(memory)
        z = memory + context.to(memory.dtype)
        for layer in self.blocks:
            z = run(layer, z, memory, self.grid, self.pixel * 6, self.wet)
        result = self.decode(z, x, valid)
        return result if train_aux else result[0]

    def objective(self, outputs, target, valid, history, observed, packed):
        pred, parts = outputs
        pred = pred.movedim(2, -1).float() * self.std + self.mean
        truth = target.movedim(2, -1).float() * self.std + self.mean
        mask = valid.movedim(2, -1)
        issue = history[:, -1:].reshape_as(pred[:, :1]) * self.std + self.mean
        observed = observed[:, -1:].reshape_as(issue)
        support = torch.cat((observed, mask), 1)
        pair = support[:, 1:] & support[:, :-1]

        def avg(error, known):
            weight = known * self.area
            return (error.masked_fill(~known, 0) * weight).sum() / weight.sum().clamp_min(1.)

        def differences(x):
            seq = torch.cat((issue, x), 1)
            s, c = seq[..., 3], seq[..., 4]
            # Circular increment: sin and cos of the relative angle across 0/360.
            turn = torch.stack((s[:, 1:] * c[:, :-1] - c[:, 1:] * s[:, :-1],
                                s[:, 1:] * s[:, :-1] + c[:, 1:] * c[:, :-1]), -1)
            dx = seq.diff(dim=1)
            return torch.cat((dx[..., :3], turn, dx[..., 5:]), -1)

        def tasks(error, known):
            values = []
            for start, end in ((0, 2), (2, 3), (3, 5), (5, 6), (6, 8)):
                norm = self.std[start:end].norm().clamp_min(1e-4)
                e = error[..., start:end].norm(dim=-1) / norm
                values.append(avg(.5 * (e + e.square()), known[..., start:end].all(-1)))
            return torch.stack(values).mean()

        main = tasks(pred - truth, mask)
        trajectory = tasks(differences(pred) - differences(truth), pair)
        labels, known = decode_partitions(packed, physical=True)
        scale = self.std[[2, 5, 3, 4]].clamp_min(1e-4)
        def match(candidate):
            err = (candidate - labels).abs() / scale
            return (err * known).sum(-1)

        cost = match(parts)
        other = match(parts[..., [0, 2, 1], :])
        joint = cost[..., 0] + torch.minimum(cost[..., 1:].sum(-1), other[..., 1:].sum(-1))
        auxiliary = (joint * self.area).sum() / (known.sum((-2, -1)) * self.area).sum().clamp_min(1.)
        return main + .2 * trajectory + .1 * auxiliary


"""Train and compare joint ocean forecasts, coupled graphs and frozen-backbone correctors."""

import argparse
import json
import math
import os
from pathlib import Path
import random
from time import monotonic
from uuid import uuid4

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler

from model.ocean_correctors import PartitionedAttention, PnPOceanCorrector, WindResponseCorrector
from model.coupled_ocean_graph import CoupledOceanGraph
from model.partition_wave_recurrence import PartitionWaveRecurrence
from model.wave_energy_graph import WaveEnergyGraph
from model.history_wave_graph import HistoryWaveGraph
from model.full_history_graph import FullHistoryGraph
from model.phase_graph import PhaseGraph
from model.coupled_trajectory_graph import CoupledTrajectoryGraph
from model.multiscale_trajectory import MultiscaleTrajectoryGraph
from utils.ocean_experiment import FORECAST_METRICS, add_forecast_metrics, save_checkpoint, validation_score, write_json
from utils.ocean_forecast_windows import ForecastWindows


HISTORY_STAGE = "coupled-graph-history"
FULL_HISTORY_STAGE = "coupled-graph-full-history"
PHASE_STAGE = "coupled-graph-phase"
TRAJECTORY_STAGE = "coupled-trajectory"
MULTISCALE_STAGE = "multiscale-trajectory"
WAVE_ENERGY_STAGES = {
    FULL_HISTORY_STAGE: dict(redistribute=True, update_direction=True),
    HISTORY_STAGE: dict(redistribute=True, update_direction=True),
    "coupled-graph-source": dict(redistribute=False, update_direction=False),
    "coupled-graph-transport": dict(redistribute=True, update_direction=False),
    "coupled-graph-direction": dict(redistribute=True, update_direction=True),
}


class ComparisonWindows(ForecastWindows):
    def __init__(self, training, partitions, split, meta, cache_dir=None, limit=None, partition_targets=False):
        super().__init__(str(training / "data_grid.npy"), training / "indices.npz", split,
                         sample_len=meta["sample_len"], predict_len=meta["predict_len"],
                         forecast_offsets=meta["forecast_offsets"], zero_is_missing=meta["zero_is_missing"])
        self.grid = self.data.shape[1:3]
        self.partitions = np.load(partitions, mmap_mode="r")
        if self.partitions.shape != (*self.data.shape[:-1], 3, 3) or len(self) != meta[f"{split}_samples"]:
            raise ValueError(f"Misaligned {split} ocean and partition data.")
        if limit:
            self.indices = self.indices[:limit]
        self.cached = None
        self.partition_targets = partition_targets
        if cache_dir is not None:
            self.cached = np.load(cache_dir / f"{split}.npy", mmap_mode="r")
            if self.cached.shape != (len(self), self.predict_len, 8, *self.grid):
                raise ValueError(f"Incorrect frozen forecast shape for {split}.")
            np.testing.assert_array_equal(self.indices, np.load(cache_dir / f"{split}-indices.npy"))

    def __getitem__(self, index):
        start = self.indices[index]
        if self.cached is None:
            history, target, _, observed, valid = super().__getitem__(index)
            inputs = (history, observed, torch.from_numpy(self.partitions[start + self.history]))
            target = target.reshape(self.predict_len, *self.grid, 8)
            valid = valid[-self.predict_len:].reshape_as(target)
        else:
            raw = torch.from_numpy(self.cached[index].copy())
            latest = torch.from_numpy(self.partitions[start + self.history[-1]].copy())
            inputs = (raw, latest)
            target = torch.from_numpy(self.data[start + self.forecast]).float()
            valid = target.isfinite() & self.ocean_mask.view(*self.grid, 1)
            if self.zero_is_missing:
                valid &= target != 0
            target = target.masked_fill(~valid, 0)
        sample = (inputs, target.movedim(-1, 1), valid.movedim(-1, 1))
        if self.partition_targets:
            return (*sample, torch.from_numpy(self.partitions[start + self.forecast]))
        return sample


def history_forecast_loss(pred, target, valid, area, mean, std):
    """Physical vector and circular errors with the same grouping as validation."""
    def average(error, mask, extra=1.):
        weights = mask * area * extra
        return (error.masked_fill(~mask, 0) * weights).sum() / weights.sum().clamp_min(1e-6)

    def mixed(error):
        return 0.5 * (error.abs() + error.square())

    delta = (pred.float() - target).masked_fill(~valid, 0)
    def vector(channels):
        scale = std[channels]
        error = (delta[:, :, channels] * scale[:, None, None]).norm(dim=2) / scale.norm().clamp_min(1e-6)
        return average(mixed(error), valid[:, :, channels].all(2))

    high = target[:, :, 2] * std[2] + mean[2] >= 4
    height = average(mixed(delta[:, :, 2]), valid[:, :, 2], 1 + 0.5 * high)
    period = average(mixed(delta[:, :, 5]), valid[:, :, 5])
    def direction(x):
        raw = x[:, :, 3:5] * std[3:5, None, None] + mean[3:5, None, None]
        return torch.nn.functional.normalize(raw, dim=2, eps=1e-4)

    # Chord distance avoids undefined atan2 gradients at zero-length forecasts.
    chord = (direction(pred.float()) - direction(target)).norm(dim=2)
    bearing = average(chord / (2 * math.sin(math.pi / 8)), valid[:, :, 3:5].all(2))
    wave = 0.6 * height + 0.2 * period + 0.2 * bearing
    return (vector(slice(0, 2)) + wave + vector(slice(6, 8))) / 3


def modality_loss(pred, target, valid):
    axes = (0, 1, 3, 4)
    count = valid.sum(axes)
    mae = (pred - target).abs().masked_fill(~valid, 0).sum(axes) / count.clamp_min(1)
    active = count > 0
    errors, groups = [], []
    for field in (slice(0, 2), slice(2, 6), slice(6, 8)):
        errors.append(mae[field].sum() / active[field].sum().clamp_min(1))
        groups.append(active[field].any())
    return torch.stack(errors).sum() / torch.stack(groups).sum().clamp_min(1)


def forward(model, inputs, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(*(x.to(device, non_blocking=True) for x in inputs)).float()


@torch.inference_mode()
def evaluate(model, loader, device, mean, std, area, cache=None):
    model.eval()
    leads = loader.dataset.predict_len
    totals = torch.zeros(len(FORECAST_METRICS), 2, leads, device=device, dtype=torch.float64)
    accumulators = dict(zip(FORECAST_METRICS, totals))

    def add(name, error, valid):
        weight = valid * area
        accumulators[name][0] += (error * weight).sum((0, 2, 3), dtype=torch.float64)
        accumulators[name][1] += weight.sum((0, 2, 3), dtype=torch.float64)

    offset = 0
    for inputs, target, valid in loader:
        pred = forward(model, inputs, device)
        if cache is not None:
            cache[offset:offset + len(pred)] = pred.cpu().numpy()
        offset += len(pred)
        add_forecast_metrics(pred.movedim(2, -1), target.to(device).movedim(2, -1),
                             valid.to(device).movedim(2, -1), mean, std, add)
    if offset != len(loader.sampler):
        raise RuntimeError("Evaluation did not cover every assigned window.")
    if dist.is_initialized():
        dist.all_reduce(totals)
    report = {}
    for name, (error, count) in accumulators.items():
        values = error / count.clamp_min(1)
        if name.endswith("rmse"):
            values = values.sqrt()
        if not values.isfinite().all() or (name != "high_sea_rmse" and (count == 0).any()):
            raise RuntimeError(f"Invalid {name} on the evaluation grid.")
        report[name] = [v if n else None for v, n in zip(values.tolist(), count.tolist())]
    return report


def load_phase_backbone(base, checkpoint, common):
    config = json.loads((checkpoint.parent / "config.json").read_text())
    if (config.get("stage") != FULL_HISTORY_STAGE or config.get("wave_state_version") != 7
            or any(config[k] != common[k] for k in ("training", "partitions", "leads_hours"))):
        raise ValueError("The phase graph requires the matching full-history grid and partition inputs.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    best = state.get("best", state)
    if best["run_id"] != config["run_id"]:
        raise ValueError("Full-history checkpoint and configuration belong to different runs.")
    base.load_state_dict(best["model"])
    return dict(run_id=best["run_id"], epoch=best["epoch"], stage=FULL_HISTORY_STAGE)


def run(args, device, rank=0, world_size=1):
    distributed = world_size > 1
    meta = json.loads((args.training / "meta.json").read_text())
    offsets = meta["forecast_offsets"]
    if (meta["time_step"], meta["sample_len"], offsets, meta["n_features"]) != ("3h", 25, list(range(1, 9)), 8):
        raise ValueError("Expected the 25-frame, eight-field, three-hourly joint ocean experiment.")
    leads = [3 * n for n in offsets]
    splits = ("train", "val", "test")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    ocean = np.load(args.training / "ocean_mask_2d.npy").astype(bool)
    coords = np.load(args.training / "coords.npy").reshape(*ocean.shape, 2)
    norms = [np.load(args.training / name).ravel() for name in ("norm_mean.npy", "norm_std.npy")]
    mean, std = [torch.as_tensor(v, device=device) for v in norms]
    area = torch.as_tensor(np.cos(np.deg2rad(coords[..., 0])), dtype=torch.float32, device=device)
    common = dict(training=str(args.training.resolve()), partitions=str(args.partitions.resolve()),
                  seed=args.seed, epochs=args.epochs, lr=args.lr, limit=args.limit, leads_hours=leads,
                  windows={s: min(args.limit or meta[f"{s}_samples"], meta[f"{s}_samples"]) for s in splits})
    cache_dir = args.output / "cache"
    attention_dir = args.output / "attention"
    is_response = args.stage in ("response", "response-current-lead")
    is_recurrence = args.stage in ("wave-upstream", "wave-in-place")
    wave_variant = WAVE_ENERGY_STAGES.get(args.stage)
    is_phase = args.stage == PHASE_STAGE
    is_trajectory = args.stage in (TRAJECTORY_STAGE, MULTISCALE_STAGE)
    is_graph = args.stage == "coupled-graph" or wave_variant is not None
    turn_loss_weight = 0.1 if wave_variant and wave_variant["update_direction"] else 0.
    is_corrector = is_response or is_recurrence or args.stage == "pnp"
    if args.stage == "pnp" and args.pnp_source is None:
        raise ValueError("Supply --pnp-source pointing to the authors' PnP-Corrector checkout.")
    uses_history = args.stage in (HISTORY_STAGE, FULL_HISTORY_STAGE)
    source = None
    if args.stage == MULTISCALE_STAGE:
        model = MultiscaleTrajectoryGraph(ocean, coords, norms, len(leads), meta["sample_len"])
    elif is_trajectory:
        model = CoupledTrajectoryGraph(ocean, coords, norms, len(leads), meta["sample_len"])
    elif is_phase:
        base = FullHistoryGraph(ocean, coords, norms, len(leads), history_frames=meta["sample_len"])
        path = args.history_checkpoint or args.output / FULL_HISTORY_STAGE / "best.pth"
        source = load_phase_backbone(base, path, common)
        model = PhaseGraph(base, coords, history_frames=meta["sample_len"])
    elif args.stage == FULL_HISTORY_STAGE:
        model = FullHistoryGraph(ocean, coords, norms, len(leads), history_frames=meta["sample_len"])
    elif args.stage == HISTORY_STAGE:
        model = HistoryWaveGraph(ocean, coords, norms, len(leads))
    elif wave_variant is not None:
        model = WaveEnergyGraph(ocean, coords, norms, len(leads), **wave_variant)
    elif is_graph:
        model = CoupledOceanGraph(ocean, coords, norms, len(leads))
    elif is_response:
        model = WindResponseCorrector(ocean, len(leads), current_lead_only=args.stage == "response-current-lead")
    elif is_recurrence:
        response = WindResponseCorrector(ocean, len(leads))
        model = PartitionWaveRecurrence(response, coords, norms, upstream=args.stage == "wave-upstream")
    elif args.stage == "pnp":
        model = PnPOceanCorrector(args.pnp_source, ocean, (float(coords[0, 0, 0]), float(coords[-1, 0, 0])))
    else:
        model = PartitionedAttention(ocean, norms, meta["sample_len"], len(leads))
    model.to(device)
    if is_corrector or args.stage == "cache":
        cfg = json.loads((attention_dir / "config.json").read_text())
        if any(cfg[k] != v for k, v in common.items()):
            raise ValueError("The frozen backbone was trained with a different configuration.")
        result = json.loads((attention_dir / "test_metrics.json").read_text())
        source = dict(run_id=cfg["run_id"], epoch=result["epoch"])
        if is_corrector and json.loads((cache_dir / "source.json").read_text()) != source:
            raise ValueError("The cached forecasts do not belong to this backbone.")
    if is_recurrence:
        response_dir = args.output / "response"
        response_config = json.loads((response_dir / "config.json").read_text())
        response_report = json.loads((response_dir / "test_metrics.json").read_text())
        checkpoint = torch.load(response_dir / "best.pth", map_location="cpu", weights_only=True)
        frozen_response = dict(run_id=response_config["run_id"], epoch=response_report["epoch"])
        if (response_config["stage"] != "response" or response_config["backbone"] != source
                or response_report["backbone"] != source
                or any(checkpoint[k] != v for k, v in frozen_response.items())):
            raise ValueError("The frozen wind response does not belong to this forecast cache.")
        model.response.load_state_dict(checkpoint["model"])

    order = torch.Generator()

    def loader(split, shuffle=False):
        ds = ComparisonWindows(args.training, args.partitions, split, meta,
                               cache_dir if is_corrector else None, args.limit,
                               partition_targets=(is_graph or is_phase or is_trajectory) and split == "train")
        if distributed:
            # Evaluation shards must not repeat the last window on an odd-length split.
            sampler = (DistributedSampler(ds, num_replicas=world_size, rank=rank, seed=args.seed)
                       if shuffle else range(rank, len(ds), world_size))
        else:
            sampler = RandomSampler(ds, generator=order) if shuffle else None
        return DataLoader(ds, batch_size=1, sampler=sampler, num_workers=args.workers,
                          persistent_workers=args.workers > 0, pin_memory=device.type == "cuda")

    if args.stage == "cache":
        save_path = cache_dir / "source.json"
        if save_path.exists():
            if json.loads(save_path.read_text()) != source:
                raise ValueError("The existing cache belongs to another backbone.")
            return
        state = torch.load(attention_dir / "best.pth", map_location="cpu", weights_only=True)
        if state["run_id"] != source["run_id"] or state["epoch"] != source["epoch"]:
            raise ValueError("Wrong backbone checkpoint for cache generation.")
        model.load_state_dict(state["model"])
        cache_dir.mkdir(parents=True, exist_ok=True)
        for split in splits:
            windows = loader(split)
            pending = cache_dir / f"{split}.partial.npy"
            cached = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float32,
                                               shape=(len(windows.dataset), len(leads), 8, *ocean.shape))
            report = evaluate(model, windows, device, mean, std, area, cache=cached)
            if split == "test":
                for metric in ("flow_vrmse", "wind_vrmse", "wave_height_rmse", "wave_period_rmse", "wave_direction_mae"):
                    np.testing.assert_allclose(report[metric], result[metric], rtol=1e-5, atol=1e-6)
            cached.flush()
            del cached
            pending.replace(cache_dir / f"{split}.npy")
            np.save(cache_dir / f"{split}-indices.npy", windows.dataset.indices)
            print(f"Cached {len(windows.dataset)} {split} windows from best epoch {source['epoch']}", flush=True)
        write_json(save_path, source)
        return

    dest = args.output / args.stage
    dest.mkdir(parents=True, exist_ok=True)
    cfg_path = dest / "config.json"
    config = dict(**common, stage=args.stage, backbone=source, score_hours=[9, 18],
                  parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if args.stage == "pnp":
        config["pnp_source"] = str(args.pnp_source.resolve())
    if is_recurrence:
        config["frozen_response"] = frozen_response
    if is_graph:
        config.update(node_patch=1, wave_state_version=3,
                      partition_loss_weight=0.1, historical_loss_weight=0.05)
    if wave_variant is not None:
        config.update(wave_variant, wave_state_version=5, turn_loss_weight=turn_loss_weight)
    if uses_history:
        config.update(wave_state_version=6, width=model.width, current_lags_hours=[3*t for t in model.current_lags],
                      route_loss_weight=0.05, supervised_pairs=model.supervised_pairs,
                      high_sea_weight=1.5, squared_fraction=0.5, rolling_frames=model.window_frames)
    if args.stage == FULL_HISTORY_STAGE:
        config.update(wave_state_version=7, history_frames=meta["sample_len"], append_forecasts=True,
                      rotation_prior=list(model.rotation_prior), current_change_weight=0.1)
    if is_trajectory:
        config.update(width=model.width, layers=len(model.blocks), history_frames=model.frames,
                      trajectory_weight=.2, partition_loss_weight=.1, node_patch=1)
    if args.stage == MULTISCALE_STAGE:
        config.update(scales=[1, 4, 16], paths=4, aligned_weight=model.aligned_weight, row_tile=model.tile)
    if is_phase:
        config.update(wave_state_version=8, history_frames=meta["sample_len"], frozen_backbone=True,
                      **model.loss_settings)
    if distributed or args.checkpoint_steps:
        config.update(world_size=world_size, global_batch_size=world_size, checkpoint_steps=args.checkpoint_steps)
    if rank == 0 and not cfg_path.is_file():
        write_json(cfg_path, dict(**config, run_id=uuid4().hex))
    if distributed:
        dist.barrier(device_ids=[device.index] if device.type == "cuda" else None)
    saved = json.loads(cfg_path.read_text())
    if saved.get("world_size", 1) != world_size or any(saved.get(k) != v or k not in saved for k, v in config.items()):
        raise ValueError(f"Experiment configuration differs from {cfg_path}.")
    run_id = saved["run_id"]
    if (dest / "test_metrics.json").is_file():
        return

    train = loader("train", shuffle=True)
    val = loader("val")
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.001)
    history, best = [], None
    if (dest / "last.pth").is_file():
        state = torch.load(dest / "last.pth", map_location="cpu", weights_only=True)
        if state["run_id"] != run_id:
            raise ValueError("Resume checkpoint belongs to another run.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
    training_model = model
    if distributed:
        device_ids = [device.index] if device.type == "cuda" else None
        training_model = DistributedDataParallel(model, device_ids=device_ids, broadcast_buffers=False)
    if rank == 0:
        print(f"{args.stage} on {device.type}, seed {args.seed}, {len(train.dataset)} train and "
              f"{len(val.dataset)} validation windows, {world_size} rank(s), "
              f"{len(train)} steps per epoch", flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        started = monotonic()
        training_model.train()
        if distributed:
            train.sampler.set_epoch(epoch)
        else:
            order.manual_seed(args.seed + epoch)
        total = torch.zeros((), device=device)
        for step, (inputs, target, valid, *labels) in enumerate(train, 1):
            optimizer.zero_grad(set_to_none=True)
            target, valid = target.to(device), valid.to(device)
            if is_phase or is_graph or is_trajectory:
                inputs = tuple(x.to(device, non_blocking=True) for x in inputs)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    outputs = training_model(*inputs, train_aux=True, checkpoint_steps=args.checkpoint_steps)
                packed = labels[0].to(device, non_blocking=True)
                pred = outputs[0]
            else:
                pred = forward(model, inputs, device)
            if is_phase or is_trajectory:
                loss = model.objective(outputs, target, valid, *inputs[:2], packed)
            elif uses_history:
                loss = history_forecast_loss(pred, target, valid, area, mean, std)
            else:
                loss = modality_loss(pred, target, valid)
            if is_graph:
                partition_loss = model.partition_loss(outputs[1], packed)
                auxiliary = 0.1 * partition_loss / std[2] + 0.05 * outputs[2]
                if uses_history:
                    auxiliary = auxiliary + config["route_loss_weight"] * outputs[3]
                if args.stage == FULL_HISTORY_STAGE:
                    change_loss = model.current_change_loss(pred, target, valid, *inputs[:2])
                    auxiliary = auxiliary + config["current_change_weight"] * change_loss
                if turn_loss_weight:
                    auxiliary = auxiliary + turn_loss_weight * model.turn_loss(pred, target, valid, *inputs[:2])
                loss = loss + auxiliary
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
            if rank == 0 and ((epoch == 1 and step in (1, 10, 30)) or step % 200 == 0):
                extra = f"route KL {float(outputs[3].detach()):.5f}, " if uses_history else ""
                if args.stage == FULL_HISTORY_STAGE:
                    extra += f"current change {float(change_loss.detach()):.5f}, "
                if is_trajectory and device.type == "cuda":
                    extra += f"peak reserved {torch.cuda.max_memory_reserved(device)/1024**3:.2f} GiB, "
                print(f"{args.stage} epoch {epoch} step {step}/{len(train)}, loss {float(loss):.5f}, "
                      f"{extra}elapsed {monotonic()-started:.1f}s", flush=True)
        if distributed:
            dist.all_reduce(total)
        report = evaluate(model, val, device, mean, std, area)
        score = float(validation_score(report, norms[1], [leads.index(h) for h in (9, 18)]))
        if not math.isfinite(score):
            raise RuntimeError("Nonfinite validation score.")
        history.append(dict(epoch=epoch, score=score, loss=float(total / (len(train) * world_size)),
                            elapsed_s=monotonic() - started, **report))
        if best is None or score < best["score"]:
            best = dict(run_id=run_id, epoch=epoch, score=score,
                        model={n: p.detach().cpu().clone() for n, p in model.state_dict().items()})
        if rank == 0:
            save_checkpoint(dest / "last.pth", dict(run_id=run_id, model=model.state_dict(),
                                                    optimizer=optimizer.state_dict(), history=history, best=best))
            write_json(dest / "training_history.json", history)
            print(f"{args.stage} epoch {epoch}, score {score:.6f}, elapsed {history[-1]['elapsed_s']:.1f}s", flush=True)
    if rank == 0:
        save_checkpoint(dest / "best.pth", best)
    model.load_state_dict(best["model"])
    test = loader("test")
    report = evaluate(model, test, device, mean, std, area)
    if rank == 0:
        write_json(dest / "test_metrics.json", dict(stage=args.stage, epoch=best["epoch"], backbone=source,
                                                    test_windows=len(test.dataset), leads_hours=leads, **report))


def launch(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device(args.device)
    graph_stage = args.stage in ("coupled-graph", MULTISCALE_STAGE, TRAJECTORY_STAGE, PHASE_STAGE) or args.stage in WAVE_ENERGY_STAGES
    if (world_size > 1 or args.checkpoint_steps) and not graph_stage:
        raise ValueError("Distributed training and step checkpointing support the coupled graph stages.")
    if world_size > 1 and device.type not in ("cpu", "cuda"):
        raise ValueError("Distributed graph training requires a CPU or CUDA device.")
    if args.cuda_memory_gib is not None and device.type != "cuda":
        raise ValueError("A CUDA memory limit requires a CUDA device.")
    if device.type == "cuda":
        index = int(os.environ["LOCAL_RANK"]) if world_size > 1 else (device.index or 0)
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
        if args.cuda_memory_gib is not None:
            capacity = torch.cuda.get_device_properties(device).total_memory
            fraction = min(1., args.cuda_memory_gib * 1024**3 / capacity)
            torch.cuda.set_per_process_memory_fraction(fraction, device)
            print(f"rank {rank} on {device}: CUDA allocator cap {fraction * capacity / 1024**3:.2f} GiB", flush=True)
    if world_size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    try:
        run(args, device, rank, world_size)
        if device.type == "cuda":
            print(f"rank {rank} peak CUDA reserved: {torch.cuda.max_memory_reserved(device) / 1024**3:.2f} GiB",
                  flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("attention", "cache", "response", "response-current-lead",
                                          "pnp", "wave-upstream", "wave-in-place", "coupled-graph", MULTISCALE_STAGE, TRAJECTORY_STAGE, PHASE_STAGE,
                                          *WAVE_ENERGY_STAGES))
    for name in ("training", "partitions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pnp-source", type=Path)
    parser.add_argument("--history-checkpoint", type=Path,
                        help="Frozen full-history best.pth or embedded best from last.pth for the phase graph.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint-steps", action="store_true", help="Recompute graph step activations in backward.")
    parser.add_argument("--cuda-memory-gib", type=float, help="Cap the PyTorch CUDA allocator on each rank.")
    parser.add_argument("--limit", type=int, help="Use the first windows of each split for a separate smoke run.")
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or args.workers < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid training budget or loader configuration.")
    if args.cuda_memory_gib is not None and (not math.isfinite(args.cuda_memory_gib) or args.cuda_memory_gib <= 0):
        parser.error("The per-rank CUDA memory limit must be positive and finite.")
    launch(args)

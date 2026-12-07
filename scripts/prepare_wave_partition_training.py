"""Prepare aligned wave partitions and cache forecasts of the frozen eight-channel model."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np


PARTITIONS = ("WW", "SW1", "SW2")
VARIABLES = tuple(f"{field}_{part}" for part in PARTITIONS for field in ("VHM0", "VTM01", "VMDR"))
PARTITION_SCALE = 0.01
MISSING = -32767


def prepare_partitions(training, source, output):
    import h5netcdf

    manifest = json.loads((source / "manifest.json").read_text())
    times = np.load(training / "timestamps.npy")
    height, width = np.load(training / "ocean_mask_2d.npy").shape
    coords = np.load(training / "coords.npy").reshape(height, width, 2)
    hours = (times - np.datetime64("1950-01-01")).astype("timedelta64[h]").astype(np.int64)
    shape = (len(times), height, width, len(PARTITIONS), 3)
    if output.exists():
        if np.load(output, mmap_mode="r").shape != shape:
            raise ValueError("Existing partition cache has the wrong shape.")
        return
    pending = output.with_suffix(".part")
    values = np.lib.format.open_memmap(pending, mode="w+", dtype=np.int16, shape=shape)
    cursor = 0
    for row in manifest["files"]:
        with h5netcdf.File(source / row["file"], "r") as nc:
            steps = int(row["frames"])
            np.testing.assert_array_equal(nc["time"][:], hours[cursor:cursor + steps])
            np.testing.assert_array_equal(nc["latitude"][:], coords[:, 0, 0])
            np.testing.assert_array_equal(nc["longitude"][:], coords[0, :, 1])
            for index, name in enumerate(VARIABLES):
                field = nc[name]
                angle_offset = 180 if name.startswith("VMDR_") else 0
                if (field.dtype != np.int16 or field.attrs["_FillValue"] != MISSING
                        or not np.isclose(field.attrs["scale_factor"], PARTITION_SCALE)
                        or not np.isclose(field.attrs.get("add_offset", 0), angle_offset)):
                    raise ValueError(f"Unexpected packed values for {name} in {row['file']}")
                part, channel = divmod(index, 3)
                for start in range(0, steps, 32):
                    end = min(start + 32, steps)
                    values[cursor + start:cursor + end, :, :, part, channel] = field[start:end]
            cursor += steps
            print(f"Packed {cursor}/{len(times)} partition frames", flush=True)
    if cursor != len(times):
        raise ValueError("The wave partition time axis is incomplete.")
    values.flush()
    del values
    pending.replace(output)


def cache_backbone(training, checkpoint, output, workers):
    import torch
    from torch.utils.data import DataLoader

    from model.tide_conditioned_forecast import HistoricalTideForecast
    from utils.ocean_forecast_windows import ForecastWindows

    meta = json.loads((training / "meta.json").read_text())
    offsets = meta["forecast_offsets"]
    frames, leads = meta["sample_len"], len(offsets)
    mask = np.load(training / "ocean_mask_2d.npy").astype(bool)
    norm = tuple(np.load(training / name).reshape(-1) for name in ("norm_mean.npy", "norm_std.npy"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HistoricalTideForecast(mask, norm, leads, history_attention_frames=frames,
                                   residual_current=True, ocean_neighbor_attention=True,
                                   local_spacetime_frames=frames)
    model.load_trainable_checkpoint(checkpoint)
    model.to(device).eval()
    height, width = mask.shape
    for split in ("train", "val", "test"):
        ds = ForecastWindows(training / "data_grid.npy", training / "indices.npz", split=split,
                          sample_len=frames, predict_len=leads, forecast_offsets=offsets,
                          zero_is_missing=meta["zero_is_missing"])
        path = output / f"backbone-{split}.npy"
        shape = (len(ds), leads, height, width, 6)
        if path.exists():
            if np.load(path, mmap_mode="r").shape != shape:
                raise ValueError(f"Unexpected cached {split} forecast shape.")
            continue
        pending = path.with_suffix(".part")
        cache = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float32, shape=shape)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda")
        started = monotonic()
        with torch.inference_mode():
            for i, (x, _, timestamp, known, _) in enumerate(loader):
                known = known.to(device, non_blocking=True)
                x = x.to(device, non_blocking=True).masked_fill(~known, 0)
                stamp = timestamp.to(device, non_blocking=True)
                flat = x.transpose(1, 2).reshape(1, height * width, -1)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    result, _, _ = model(flat, stamp, None, known)
                parts = [result[name][0].unflatten(-1, (leads, channels)).transpose(0, 1)
                         for name, channels in (("wave", 4), ("wind", 2))]
                cache[i] = torch.cat(parts, dim=-1).reshape(*shape[1:]).float().cpu().numpy()
                if (i + 1) % 100 == 0 or i + 1 == len(ds):
                    print(f"Frozen forecasts {split} {i + 1}/{len(ds)} in {monotonic() - started:.0f}s", flush=True)
        cache.flush()
        del cache
        pending.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("partitions", "backbone"))
    parser.add_argument("training", type=Path)
    parser.add_argument("source", type=Path, help="Partition files directory or frozen backbone checkpoint.")
    parser.add_argument("output", type=Path, help="Prepared partition file or frozen forecast cache directory.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "partitions":
        prepare_partitions(args.training, args.source, args.output)
    else:
        cache_backbone(args.training, args.source, args.output, args.workers)

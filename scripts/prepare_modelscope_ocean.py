"""Create full-grid training windows for the published Northwest Pacific 3-hour dataset."""

import argparse
import json
from pathlib import Path

import numpy as np


SHARED_FILES = (
    "data_grid.npy", "ocean_mask_2d.npy", "timestamps.npy", "norm_mean.npy", "norm_std.npy", "ocean_adj.csv",
)


def prepare(source, output, south, west, history, leads, issue_stride):
    meta = json.loads((source / "meta.json").read_text())
    steps, rows, columns, features = (meta[k] for k in ("time_steps", "n_lat", "n_lon", "n_features"))
    if (meta.get("tensor_layout") != "T,H,W,C" or meta.get("time_step") != "3h"
            or features != 8 or meta["n_nodes"] != rows * columns):
        raise ValueError("Expected the published 3-hour Northwest Pacific grid metadata.")
    for name in SHARED_FILES:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    grid = np.load(source / "data_grid.npy", mmap_mode="r")
    if grid.shape != (steps, rows, columns, features) or grid.dtype != np.float32:
        raise ValueError("Grid shape or data type does not match the published format.")
    timestamps = np.load(source / "timestamps.npy").astype("datetime64[ns]")
    if timestamps.shape != (steps,) or not np.all(np.diff(timestamps) == np.timedelta64(3, "h")):
        raise ValueError("Expected a complete 3-hour time axis.")
    if np.load(source / "ocean_mask_2d.npy").shape != (rows, columns):
        raise ValueError("The ocean mask does not match the grid.")
    if history < 1 or issue_stride < 1 or not leads or any(lead < 1 for lead in leads):
        raise ValueError("History, lead offsets and issue stride must be positive.")
    if leads != [leads[0] * lead for lead in range(1, len(leads) + 1)]:
        raise ValueError("Forecast offsets must be equally spaced from the issue time.")

    original_length = meta["sample_len"] + meta["predict_len"]
    window_length = history + leads[-1]
    with np.load(source / "indices.npz") as original:
        indices = {}
        previous_end = 0
        for split in ("train", "val", "test"):
            key = f"{split}_idx"
            starts = original[key]
            if starts.ndim != 1 or not len(starts) or not np.all(np.diff(starts) == 1):
                raise ValueError(f"Expected consecutive source windows in {split}.")
            start, end = int(starts[0]), int(starts[-1]) + original_length
            if start < previous_end or end > steps:
                raise ValueError(f"Invalid or overlapping source time range in {split}.")
            previous_end = end
            # Align issue times to the same cadence across splits without crossing their boundaries.
            first = start + (-(start + history - 1) % issue_stride)
            indices[key] = np.arange(first, end - window_length + 1, issue_stride, dtype=np.int64)
            if not len(indices[key]):
                raise ValueError(f"No full training-view windows in {split}.")
            meta[f"{split}_samples"] = len(indices[key])

    resolution = meta["resolution"]
    lat = south + np.arange(rows, dtype=np.float32) * resolution
    lon = west + np.arange(columns, dtype=np.float32) * resolution
    coordinates = np.stack(np.meshgrid(lat, lon, indexing="ij"), -1).reshape(-1, 2)
    # The published grid replaces missing ocean values with zero after normalization.
    meta.update(sample_len=history, predict_len=len(leads), forecast_offsets=leads,
                issue_stride=issue_stride, zero_is_missing=True)
    output.mkdir(parents=True)
    for name in SHARED_FILES:
        (output / name).symlink_to((source / name).resolve())
    np.save(output / "coords.npy", coordinates)
    np.savez_compressed(output / "indices.npz", **indices)
    (output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--south", type=float, default=0.5)
    parser.add_argument("--west", type=float, default=100.5)
    parser.add_argument("--history", type=int, default=25)
    parser.add_argument("--leads", nargs="+", type=int, default=[3, 6, 9], help="Lead offsets in 3-hour frames")
    parser.add_argument("--issue-stride", type=int, default=3, help="Interval between issue times in frames")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.south, args.west, args.history, args.leads, args.issue_stride),
                     indent=2))

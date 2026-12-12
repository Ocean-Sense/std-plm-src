"""Physical verification metrics and experiment file persistence."""

import json

import numpy as np
import torch


FORECAST_METRICS = ("flow_vrmse", "wind_vrmse", "wave_height_rmse", "wave_period_rmse",
                    "wave_direction_mae", "high_sea_rmse")


def add_forecast_metrics(pred, target, valid, mean, std, add):
    """Accumulate the common physical metrics on tensors with channels last."""
    y, truth = pred * std + mean, target * std + mean
    sq = ((pred - target) * std).square()
    add("flow_vrmse", sq[..., :2].sum(-1), valid[..., :2].all(-1))
    add("wind_vrmse", sq[..., 6:].sum(-1), valid[..., 6:].all(-1))
    add("wave_height_rmse", sq[..., 2], valid[..., 2])
    add("wave_period_rmse", sq[..., 5], valid[..., 5])
    direction = torch.atan2(y[..., 3], y[..., 4]) - torch.atan2(truth[..., 3], truth[..., 4])
    add("wave_direction_mae", torch.atan2(direction.sin(), direction.cos()).abs().rad2deg(),
        valid[..., 3:5].all(-1))
    add("high_sea_rmse", sq[..., 2], valid[..., 2] & (truth[..., 2] >= 4))


def validation_score(report, std, positions):
    # Put the five physical-unit metrics on a common scale before weighting modalities equally.
    def mean_at_leads(key, scale):
        return sum(report[key][index] for index in positions) / (len(positions) * scale)

    wave = (0.6 * mean_at_leads("wave_height_rmse", std[2])
            + 0.2 * mean_at_leads("wave_period_rmse", std[5])
            + 0.2 * mean_at_leads("wave_direction_mae", 45))
    return (wave + mean_at_leads("flow_vrmse", np.linalg.norm(std[:2]))
            + mean_at_leads("wind_vrmse", np.linalg.norm(std[6:8]))) / 3


def save_checkpoint(path, state):
    pending = path.with_suffix(".tmp")
    torch.save(state, pending)
    pending.replace(path)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)

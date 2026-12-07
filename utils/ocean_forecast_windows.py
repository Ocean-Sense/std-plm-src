"""Masked history and multi-horizon targets for the joint forecast experiment."""

import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ForecastWindows(Dataset):
    def __init__(self, data_path, indices_path, split='train', sample_len=9, predict_len=3,
                 history_stride=1, forecast_offsets=None, zero_is_missing=False):
        data_dir = os.path.dirname(data_path)
        # 【修复2】：必须用 'r' (只读)，保护你的 24GB 内存不被多进程吃光！
        self.data = np.load(data_path, mmap_mode='r')
        if self.data.ndim not in (3, 4):
            raise ValueError("Ocean data must use T,N,C or T,H,W,C layout.")
        self.node_shape = (int(np.prod(self.data.shape[1:-1])), self.data.shape[-1])
        with np.load(indices_path) as indices:
            self.indices = indices[f'{split}_idx']
        if history_stride < 1 or (sample_len - 1) % history_stride:
            raise ValueError("History stride must preserve the first and last frames.")
        if forecast_offsets is None:
            forecast_offsets = range(1, predict_len + 1)
        forecast_offsets = np.asarray(forecast_offsets, dtype=np.int64)
        if (
            forecast_offsets.shape != (predict_len,)
            or predict_len < 1
            or forecast_offsets[0] < 1
            or not np.all(np.diff(forecast_offsets) > 0)
        ):
            raise ValueError("Forecast offsets must be positive and strictly increasing.")
        self.history = np.arange(sample_len)
        self.available_history = torch.from_numpy(self.history % history_stride == 0).view(-1, 1, 1)
        self.forecast = sample_len - 1 + forecast_offsets
        self.window = int(self.forecast[-1]) + 1
        self.sample_len = len(self.history)
        self.predict_len = predict_len
        self.zero_is_missing = zero_is_missing
        self.retained_frames = np.concatenate([self.history, self.forecast])

        # 【修复3】：让搬运工认识真实的海洋地图和真实的时间
        mask_path = os.path.join(data_dir, 'ocean_mask.npy')
        if not os.path.isfile(mask_path):
            mask_path = os.path.join(data_dir, 'ocean_mask_2d.npy')
        ocean_mask = np.load(mask_path).reshape(-1)
        if ocean_mask.size != self.node_shape[0]:
            raise ValueError("Ocean mask size must match the number of data nodes.")
        self.ocean_mask = torch.as_tensor(ocean_mask, dtype=torch.bool)
        self.timestamps = pd.to_datetime(np.load(f'{data_dir}/timestamps.npy'))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start_t = self.indices[idx]
        end_t = start_t + self.window

        window_data = self.data[start_t:end_t]
        x = torch.from_numpy(window_data[self.history].reshape(self.sample_len, *self.node_shape)).float()
        y = torch.from_numpy(window_data[self.forecast].reshape(self.predict_len, *self.node_shape)).float()

        # 【修复4】：传入真实的时间 (星期、小时、分钟)
        t_slice = self.timestamps[start_t + self.retained_frames]
        timestamp = torch.zeros((len(self.retained_frames), 5), dtype=torch.float32)
        timestamp[:, 2] = torch.tensor(t_slice.dayofweek.values)
        timestamp[:, 3] = torch.tensor(t_slice.hour.values)
        timestamp[:, 4] = torch.tensor(t_slice.minute.values)

        # 【修复5】：给陆地打上 0 的标签，模型算误差时会自动忽略陆地
        ocean = self.ocean_mask.view(1, -1, 1)
        cond_mask = x.isfinite() & ocean & self.available_history
        target_mask = y.isfinite() & ocean
        if self.zero_is_missing:
            cond_mask &= x != 0
            target_mask &= y != 0
        ob_mask = torch.cat((cond_mask, target_mask))
        x = x.masked_fill(~cond_mask, 0)
        y = y.masked_fill(~target_mask, 0)

        return x, y, timestamp, cond_mask, ob_mask

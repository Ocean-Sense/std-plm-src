import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from model.ocean_correctors import PartitionedAttention, WindResponseCorrector, corrector_inputs
from model.partition_wave_recurrence import PartitionWaveRecurrence
from scripts.train_ocean_correctors import ComparisonWindows


class OceanCorrectorTest(unittest.TestCase):
    def test_wave_budget_moves_upstream_energy_with_frozen_other_fields(self):
        torch.manual_seed(42)
        height, width = 9, 13
        ocean = torch.ones(height, width, dtype=torch.bool)
        coords = torch.cartesian_prod(torch.arange(height) / 4, 120 + torch.arange(width) / 4)
        coords = coords.reshape(height, width, 2)
        norms = torch.zeros(8), torch.ones(8)
        response = WindResponseCorrector(ocean, 8)
        upstream = PartitionWaveRecurrence(response, coords, norms, upstream=True)
        local = PartitionWaveRecurrence(response, coords, norms, upstream=False)
        local.load_state_dict(upstream.state_dict())
        forecast = torch.ones(1, 8, 8, height, width)
        packed = torch.tensor([[400, 7000, 9000], [200, 8000, 9000], [100, 9000, 9000]],
                              dtype=torch.int16).expand(1, height, width, 3, 3).clone()
        changed = packed.clone()
        changed[:, 4, 2, :, 0] *= 2
        a, b = upstream(forecast, packed), upstream(forecast, changed)
        self.assertGreater((b - a)[0, 0, 2, 4, 4].item(), 0)
        torch.testing.assert_close(local(forecast, packed)[:, :, 2, 4, 4],
                                   local(forecast, changed)[:, :, 2, 4, 4])
        fixed = response(forecast, packed)
        for values in (a, local(forecast, packed)):
            for channels in (slice(0, 2), slice(3, 8)):
                torch.testing.assert_close(values[:, :, channels], fixed[:, :, channels], rtol=0, atol=0)
        a[:, :, 2].mean().backward()
        self.assertGreater(upstream.budget.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in response.parameters()))

    def test_signed_wind_response_uses_only_its_forecast_prefix(self):
        torch.manual_seed(11)
        ocean = torch.ones(9, 13, dtype=torch.bool)
        ocean[0, 0] = False
        raw = torch.randn(1, 8, 8, 9, 13)
        parts = torch.tensor([[150, 550, 1800], [130, 900, 5000], [70, 700, 400]], dtype=torch.int16)
        parts = parts.expand(1, 9, 13, 3, 3)
        model = WindResponseCorrector(ocean, 8)
        torch.testing.assert_close(model(raw, parts), raw.masked_fill(~ocean, 0))
        with torch.no_grad():
            model.wind.weight.normal_(std=0.05)
        result = model(raw, parts)
        later_changed = raw.clone()
        later_changed[:, 4:] += 5
        torch.testing.assert_close(result[:, :4], model(later_changed, parts)[:, :4])
        self.assertEqual(result[..., 0, 0].abs().sum().item(), 0)
        result[:, 5, 2].mean().backward()
        for layer in (model.wind, model.wind_value, model.wave_response, model.query):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_shared_backbone_and_postprocessors_receive_partition_history(self):
        torch.manual_seed(29)
        ocean = torch.ones(5, 6, dtype=torch.bool)
        history = torch.randn(1, 3, 30, 8)
        packed = torch.tensor([[120, 550, 2000], [150, 810, 900], [60, 650, 4800]], dtype=torch.int16)
        packed = packed.expand(1, 3, 5, 6, 3, 3).clone()
        model = PartitionedAttention(ocean, (torch.zeros(8), torch.ones(8)), 3, 8)
        valid = torch.ones_like(history, dtype=torch.bool)
        raw = model(history, valid, packed)
        torch.testing.assert_close(raw, model(history, valid, packed[..., [0, 2, 1], :]))
        changed = packed.clone()
        changed[:, 0, ..., 0, 0] += 100
        self.assertFalse(torch.allclose(raw, model(history, valid, changed)))
        raw.mean().backward()
        self.assertGreater(model.partitions[0][0].weight.grad.abs().sum().item(), 0)
        both = corrector_inputs(raw, packed[:, -1], ocean)
        self.assertEqual(both.shape, (1, 8, 12, 5, 6))
        self.assertAlmostEqual(both[0, 0, 8, 0, 0].item(), 120**2 / (120**2 + 150**2 + 60**2))

    def test_cache_preserves_windows_targets_masks_and_last_known_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = np.ones((16, 3, 4, 8), np.float32)
            data[6, 1, 1, 2] = 0
            data[7, 1, 2, 4] = np.nan
            np.save(root / "data_grid.npy", data)
            np.save(root / "timestamps.npy", np.arange(16).astype("datetime64[h]"))
            np.save(root / "ocean_mask_2d.npy", np.ones((3, 4), bool))
            np.savez(root / "indices.npz", train_idx=[2, 3])
            packed = np.broadcast_to(np.arange(16, dtype=np.int16)[:, None, None, None, None], (16, 3, 4, 3, 3))
            np.save(root / "partitions.npy", packed)
            meta = dict(sample_len=3, predict_len=4, forecast_offsets=[1, 2, 3, 4],
                        zero_is_missing=True, train_samples=2)
            np.save(root / "train.npy", np.ones((2, 4, 8, 3, 4), np.float32))
            np.save(root / "train-indices.npy", [2, 3])
            args = (root, root / "partitions.npy", "train", meta)
            direct, cached = ComparisonWindows(*args), ComparisonWindows(*args, cache_dir=root)
            for index in range(2):
                inputs, target, valid = direct[index]
                frozen, frozen_target, frozen_valid = cached[index]
                torch.testing.assert_close(frozen_target, target)
                torch.testing.assert_close(frozen_valid, valid)
                torch.testing.assert_close(frozen[1], inputs[-1][-1])
                self.assertEqual(frozen[1].amax().item(), index + 4)
            np.save(root / "train-indices.npy", [3, 2])
            with self.assertRaises(AssertionError):
                ComparisonWindows(*args, cache_dir=root)

import unittest

import torch

from model.history_wave_graph import HistoryWaveGraph
from scripts.train_ocean_correctors import history_forecast_loss


class HistoryWaveGraphTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        h, w = 10, 18
        wet = torch.ones(h, w, dtype=torch.bool)
        wet[:3, :3] = False
        coords = torch.cartesian_prod(35 + torch.arange(h) / 4, 120 + torch.arange(w) / 4)
        self.model = HistoryWaveGraph(wet, coords.reshape(h, w, 2), (torch.zeros(8), torch.ones(8)), 8)
        history = torch.rand(1, 6, h*w, 8)
        history[..., 2] += 2
        history[..., 5] += 7
        packed = torch.tensor([[200, 600, -9000], [130, 900, 2000], [70, 1100, 9000]], dtype=torch.int16)
        self.inputs = (history, torch.ones_like(history, dtype=torch.bool), packed.expand(1, 6, h, w, 3, 3))

    def test_rollout_auxiliary_and_gates(self):
        model = self.model
        pred, waves, historical, kl = model(*self.inputs, train_aux=True, checkpoint_steps=True)
        self.assertGreater(kl.item(), 0)
        self.assertEqual(pred.shape, (1, 8, 8, 10, 18))
        self.assertTrue((pred[..., ~model.wet[0, 0]] == 0).all())
        with torch.no_grad():
            replay, _, trace = model(*self.inputs, return_trace=True)
            torch.testing.assert_close(replay, pred)
            for route, _, _ in trace:
                torch.testing.assert_close(route.weights.sum(-1), torch.ones_like(route.weights[..., 0]))
            hist, valid, packed = self.inputs
            swapped = model(hist, valid, packed[..., [0, 2, 1], :], train_aux=True)
            torch.testing.assert_close(swapped[0], pred, rtol=1e-4, atol=2e-5)
            torch.testing.assert_close(swapped[3], kl)
        (historical + kl + pred.abs().mean() + waves.mean()).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(parameter.grad.isfinite().all(), name)
        for parameter in (model.retention.weight, model.predicted, model.lag_encoder.weight,
                          model.edge_bias, model.vector_keys.weight, model.patch_qkv.weight):
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_lags_use_only_available_frames(self):
        currents = [torch.full((1, 4, 1, 1), float(t)) for t in range(1, 19)]
        for n, values in [(4, [0, 0, 0]), (9, [5, 1, 0]), (18, [14, 10, 2])]:
            self.assertEqual(self.model.lag_inputs(currents[:n])[0, ::4, 0, 0].tolist(), values)

    def test_missing_data_and_dry_patches(self):
        history, valid, packed = self.inputs
        self.model.wet.zero_()
        pred, _, _, kl = self.model(history, valid, packed, train_aux=True)
        self.assertEqual(kl.item(), 0)
        self.assertEqual(pred.abs().sum().item(), 0)
        kl.backward()
        self.assertTrue(torch.isfinite(self.model.query.weight.grad).all())

    def test_area_high_seas_and_masks(self):
        target = torch.zeros(1, 1, 8, 1, 3)
        target[:, :, 2, 0, 0] = 4
        valid = torch.ones_like(target, dtype=torch.bool)
        valid[..., 2] = False
        pred = target.clone()
        pred[:, :, 2, 0] += torch.tensor([1., 2., 100.])
        loss = history_forecast_loss(pred, target, valid, torch.tensor([[1., .5, 1.]]),
                                     torch.zeros(8), torch.ones(8))
        self.assertAlmostEqual(loss.item(), .3)

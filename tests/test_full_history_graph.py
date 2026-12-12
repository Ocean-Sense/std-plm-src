import unittest
from unittest.mock import patch

import torch

from model.full_history_graph import FullHistoryGraph


class FullHistoryGraphTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        h, w = 6, 9
        wet = torch.ones(h, w, dtype=torch.bool)
        wet[:2, :2] = False
        coords = torch.cartesian_prod(30 + torch.arange(h) / 4, 120 + torch.arange(w) / 4)
        self.model = FullHistoryGraph(wet, coords.reshape(h, w, 2), (torch.zeros(8), torch.ones(8)), 8)
        x = torch.rand(1, 25, h*w, 8)
        x[..., :2] *= .15
        x[..., 2] += 2
        x[..., 5] += 6
        parts = torch.tensor([[150, 500, 0], [90, 800, -2000], [70, 930, 5000]], dtype=torch.int16)
        self.inputs = x, torch.ones_like(x, dtype=torch.bool), parts.expand(1, 25, h, w, 3, 3)

    def test_all_prefixes_and_no_future_access(self):
        m = self.model
        x, valid, packed = self.inputs
        reads = []
        original = m.read_history

        def record(local, bank, predictions):
            reads.append((len(bank.tokens), predictions))
            return original(local, bank, predictions)

        with torch.no_grad(), patch.object(m, "read_history", side_effect=record):
            y = m(*self.inputs)
        self.assertEqual(reads, [(n, max(0, n - 25)) for n in range(1, 33)])
        with torch.no_grad():
            swapped = m(x, valid, packed[..., [0, 2, 1], :])
            torch.testing.assert_close(y, swapped, atol=2e-5, rtol=1e-4)
            m.leads = 3
            torch.testing.assert_close(y[:, :3], m(*self.inputs))
            m.leads = 8
            valid[:, 0, :, :2] = False
            masked = m(*self.inputs)
            x[:, 0, :, :2] += 4
            torch.testing.assert_close(masked, m(*self.inputs))
            valid[:, 0, :, :2] = True
            self.assertGreater((y[:, -1] - m(*self.inputs)[:, -1]).abs().max().item(), 1e-6)

    def test_rolling_change_and_checkpoint_gradients(self):
        m = self.model
        pred, waves, hist, kl = m(*self.inputs, train_aux=True, checkpoint_steps=True)
        self.assertEqual(pred.shape, (1, 8, 8, 6, 9))
        self.assertTrue((pred[..., ~m.wet[0, 0]] == 0).all())
        with torch.no_grad():
            torch.testing.assert_close(pred, m(*self.inputs))
        valid = torch.ones_like(pred, dtype=torch.bool)
        loss = m.current_change_loss(pred, torch.rand_like(pred), valid, *self.inputs[:2])
        (loss + pred.abs().mean() + hist + kl + waves.mean()).backward()
        for name, par in m.named_parameters():
            self.assertIsNotNone(par.grad, name)
            self.assertTrue(par.grad.isfinite().all(), name)
        # At +24 h the last query must still reach the first observation and all seven forecasts.
        gradients = m.lag_bias.grad[-1].abs().sum(0)
        self.assertTrue((gradients > 0).all())
        self.assertGreater(m.prediction_bias.grad.abs().sum().item(), 0)
        self.assertTrue((m.flow_update.weight.grad.abs().flatten(1).sum(1) > 0).all())

    def test_rotation_sign_gain_and_missing_pair(self):
        m = self.model
        state = torch.zeros(1, 5, 4, 1, 1)
        features = torch.zeros(1, 5, m.width, 1, 1)
        delta = torch.tensor([.1, 0.]).reshape(1, 2, 1, 1)
        known = torch.ones_like(delta[:, :1], dtype=torch.bool)
        args = state, features, state[:, :2], torch.zeros_like(delta)
        step = m.advance_current(*args, (delta, known))
        a, b = m.rotation_prior
        torch.testing.assert_close(step.flatten(), torch.tensor([.1 * a, -.1 * b]))
        torch.testing.assert_close(m.advance_current(*args, (delta, ~known)), torch.zeros_like(step))

    def test_missing_endpoints_and_direction_loss(self):
        m = self.model
        y = torch.zeros(1, 3, 8, 6, 9)
        y[:, 1:, 0] = .1
        valid = torch.ones_like(y, dtype=torch.bool)
        x, known, _ = self.inputs
        known[:, -1] = False
        self.assertAlmostEqual(m.current_change_loss(y, y, valid, x, known).item(), 0)
        self.assertGreater(m.current_change_loss(-y, y, valid, x, known).item(), 0)
        valid[:, 1] = False
        self.assertEqual(m.current_change_loss(-y, y, valid, x, known).item(), 0)
        m.wet.zero_()
        pred, _, _, kl = m(*self.inputs, train_aux=True)
        self.assertEqual(pred.abs().sum().item(), 0)
        self.assertEqual(kl.item(), 0)

import unittest

import torch

from model.coupled_trajectory_graph import CoupledTrajectoryGraph
from model.multiscale_trajectory import MultiscaleTrajectoryGraph, lookup, pool_nodes


class TestMultiscale(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        h, w = 9, 13
        lat, lon = torch.meshgrid(20+torch.arange(h)/4, 119+torch.arange(w)/4, indexing='ij')
        wet = torch.ones(h, w, dtype=torch.bool)
        wet[:4, :4] = False
        self.args = wet, torch.stack((lat, lon), -1), (torch.zeros(8), torch.ones(8))
        self.model = MultiscaleTrajectoryGraph(*self.args, tile=5)
        self.x = torch.rand(1, 25, h*w, 8)
        self.x[..., 5] += 5
        self.ok = torch.ones_like(self.x, dtype=torch.bool)
        self.ok[:, 4:8, :, 2:5] = False
        self.parts = torch.tensor([[110, 440, -9000], [80, 880, 9000], [65, 780, 0]],
                                  dtype=torch.int16).expand(1, 25, h, w, 3, 3).clone()
        self.parts[:, 8] = -32767

    def test_pooling_and_displaced_mask(self):
        nodes = torch.arange(48.).view(1, 1, 1, 6, 8, 1).expand(1, 9, 13, 6, 8, 1)
        mid, support = pool_nodes(nodes, self.model.wet, 4)
        self.assertEqual(mid.shape, (1, 3, 4, 6, 8, 1))
        self.assertFalse(support[0, 0, 0, 0])
        torch.testing.assert_close(mid[0, -1, -1], nodes[0, 0, 0])
        field = torch.arange(117.).reshape(1, 1, 9, 13)
        wet = self.model.wet[..., 0][None, None]
        grid = self.model.cells[None, :, :, None, None] - torch.tensor([1., 0.])
        got, ok = lookup(field*wet, wet, grid, 1)
        self.assertFalse(ok[:, :, 0].any())
        self.assertFalse(ok[0, 1, 4].item())
        torch.testing.assert_close(got[0, 4:, 1:, 0, 0, 0], field[0, 0, 4:, :-1])

    @torch.no_grad()
    def test_history_field_splits(self):
        old = CoupledTrajectoryGraph(*self.args)
        x, valid = old.observations(self.x, self.ok, self.parts)
        expected = old.memory(x, valid)
        chunked = torch.cat([old.memory(x[:, j:j+2], valid[:, j:j+2], j, x[:, 1:2])
                             for j in range(0, 6, 2)], 3)
        torch.testing.assert_close(chunked, expected)

    def test_tiling_gradients_and_exchange(self):
        self.x.requires_grad_()
        pred, parts, path = self.model(self.x, self.ok, self.parts, train_aux=True, checkpoint_steps=True)
        self.assertEqual(path.shape, (1, 9, 13, 3, 8, 2))
        self.assertFalse(path.requires_grad)
        self.assertFalse(pred[..., :4, :4].any())
        with torch.no_grad():
            self.model.tile = 40
            ref = self.model(self.x.masked_fill(~self.ok, -1000), self.ok, self.parts[..., [0, 2, 1], :])
            torch.testing.assert_close(pred, ref, atol=2e-6, rtol=1e-5)
        loss = self.model.objective((pred, parts, path), torch.rand_like(pred), torch.ones_like(pred).bool(),
                                    self.x, self.ok, self.parts[:, :8])
        loss.backward()
        self.assertFalse(self.x.grad[~self.ok].any())
        for name, p in self.model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)
        for layer in self.model.blocks:
            self.assertTrue((layer.routes.weight.grad.abs().sum(1) > 0).all())
            self.assertGreater(float(layer.large.mix.weight.grad.abs().sum()), 0)
            self.assertGreater(float(layer.medium.mix.weight.grad.abs().sum()), 0)

    def test_cross_field_time_and_space_edge(self):
        layer = self.model.blocks[0]
        wet = self.model.wet
        fields = torch.randn(1, 9, 13, 6, 8, 16, requires_grad=True)
        mid, mask = pool_nodes(fields, wet, 4)
        mixed = layer.medium(mid, mask)
        # A wave target at the final lead reads a different spatial cell.
        grid = torch.full((1, 1, 1, 6, 8, 2), 5.5)
        sampled, valid = lookup(mixed, mask, grid, 4)
        self.assertTrue(valid.all())
        sampled[0, 0, 0, 2, -1].sum().backward()
        self.assertGreater(float(fields.grad[0, 4:8, 4:8, 0, 0].abs().sum()), 0)
        self.assertFalse(fields.grad[0, :4, :4].any())

    def test_aligned_energy_and_masks(self):
        m = self.model
        y = torch.zeros(1, 8, 8, 9, 13)
        valid = torch.ones_like(y).bool()
        path = m.cells[None, :, :, None, None, :].expand(1, 9, 13, 3, 8, 2)
        def loss(forecast, mask):
            return m.aligned_loss(forecast, y, mask, self.x, self.ok, path)
        self.assertEqual(float(loss(y, valid)), 0)
        bad = y.clone()
        bad[:, 4, 2, 6, 7] = 2.
        self.assertGreater(float(loss(bad, valid)), 0)
        valid[:, 4, 2, 6, 7] = False
        self.assertEqual(float(loss(bad, valid)), 0)
        self.assertEqual(float(loss(bad, torch.zeros_like(valid))), 0)

        # Constant energy error following a moving feature has only an initial innovation.
        moving = y.clone()
        for t in range(8):
            moving[:, t, 2, 5, 4+t] = 2.
        all_ok = torch.ones_like(valid)
        upstream = path.clone()
        upstream[..., 2, :, 0] -= 1
        aligned = m.aligned_loss(moving, y, all_ok, self.x, self.ok, upstream)
        self.assertLess(float(aligned), float(loss(moving, all_ok)) / 5)


if __name__ == "__main__":
    unittest.main()

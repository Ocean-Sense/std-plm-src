import unittest

import torch

from model.coupled_trajectory_graph import CoupledTrajectoryGraph, masked_sample


class TrajectoryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        h, w = 6, 9
        lat, lon = torch.meshgrid(15 + torch.arange(h)/4, 120 + torch.arange(w)/4, indexing="ij")
        wet = torch.ones(h, w, dtype=torch.bool)
        wet[0, 0] = False
        self.model = CoupledTrajectoryGraph(wet, torch.stack((lat, lon), -1),
                                            (torch.zeros(8), torch.ones(8)))
        self.x = torch.rand(1, 25, h*w, 8)
        self.x[..., 5] += 4
        self.mask = torch.ones_like(self.x, dtype=torch.bool)
        self.mask[:, 4:8, :, 3:5] = False
        self.parts = torch.tensor([[120, 400, -9000], [80, 880, 9000], [65, 780, 0]],
                                  dtype=torch.int16).expand(1, 25, h, w, 3, 3).clone()
        self.parts[:, 7] = -32767

    def test_coverage_and_joint_gradients(self):
        x = self.x.requires_grad_()
        y, p = self.model(x, self.mask, self.parts, train_aux=True, checkpoint_steps=True)
        self.assertEqual(y.shape, (1, 8, 8, 6, 9))
        self.assertEqual(p.shape, (1, 8, 6, 9, 3, 4))
        self.assertTrue((y[..., 0, 0] == 0).all())
        self.assertTrue((y[:, :, [2, 5]] >= 0).all())
        grad = torch.autograd.grad(y[:, -1, 2].sum(), x, retain_graph=True)[0]
        self.assertGreater(float(grad[:, 0].abs().sum()), 0)
        self.assertGreater(float(grad[..., 6:].abs().sum()), 0)
        self.assertTrue((grad[~self.mask] == 0).all())
        target = torch.rand_like(y)
        valid = torch.ones_like(y, dtype=torch.bool)
        loss = self.model.objective((y, p), target, valid, x, self.mask, self.parts[:, -8:])
        loss.backward()
        for name, param in self.model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(param.grad.isfinite().all(), name)

    @torch.no_grad()
    def test_exchangeable_swell_and_missing_frames(self):
        y = self.model(self.x, self.mask, self.parts, train_aux=True)
        perm = [0, 2, 1]
        z = self.model(self.x.masked_fill(~self.mask, 999), self.mask, self.parts[..., perm, :])
        torch.testing.assert_close(y[0], z)
        truth = torch.ones_like(z)
        def loss(labels):
            return self.model.objective(y, truth, truth.bool(), self.x, self.mask, labels)
        torch.testing.assert_close(loss(self.parts[:, :8]), loss(self.parts[:, :8, ..., perm, :]))
        blank = self.model(self.x, torch.zeros_like(self.mask), torch.full_like(self.parts, -32767))
        self.assertTrue(blank.isfinite().all())

    def test_one_pixel_upstream_and_boundary(self):
        grid = self.model.grid - self.model.pixel * torch.tensor([1, 0])
        field = torch.arange(54.).reshape(6, 9, 1)
        moved, supported = masked_sample(field, self.model.wet, grid)
        torch.testing.assert_close(moved[1:, 1:], field[1:, :-1])
        self.assertFalse(supported[:, 0].any())
        self.assertFalse(supported[0, 1].item())


if __name__ == "__main__":
    unittest.main()

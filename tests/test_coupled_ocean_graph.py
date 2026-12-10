import unittest

import torch

from model.coupled_ocean_graph import CoupledOceanGraph


class CoupledOceanGraphTest(unittest.TestCase):
    def test_budget_replays_and_gradients_reach_routes(self):
        torch.manual_seed(42)
        height, longitude = 15, 17
        ocean = torch.ones(height, longitude, dtype=torch.bool)
        ocean[:2, :2] = False
        coords = torch.cartesian_prod(10 + torch.arange(height) / 4, 120 + torch.arange(longitude) / 4)
        coords = coords.reshape(height, longitude, 2)
        model = CoupledOceanGraph(ocean, coords, (torch.zeros(8), torch.ones(8)), 3)
        data = torch.rand(1, 5, height * longitude, 8)
        valid = torch.ones_like(data, dtype=torch.bool)
        partitions = torch.tensor([[400, 7000, 9000], [250, 8000, -9000], [110, 10000, 2000]],
                                  dtype=torch.int16)
        partitions = partitions.expand(1, 5, height, longitude, 3, 3).clone()
        partitions[:, :, 3:6, 3:6, 0, 0] = -32767
        initial = model.history_states(data, valid, partitions)[0][:, -1, 2:, :1]
        prediction, states, trace = model(data, valid, partitions, return_trace=True)
        self.assertEqual(prediction.shape, (1, 3, 8, height, longitude))
        self.assertTrue((prediction[..., :2, :2] == 0).all())
        for step, (route, survival, sources) in enumerate(trace):
            torch.testing.assert_close(route.weights.sum(-1), torch.ones_like(route.weights[..., 0]))
            initial = survival * model.transport(route, initial) + sum(sources)
            torch.testing.assert_close(states[:, step, :, :1], initial)
        swapped = model(data, valid, partitions[..., [0, 2, 1], :])
        torch.testing.assert_close(prediction, swapped, rtol=1e-4, atol=1e-5)

        pred, waves, historical = model(data, valid, partitions, train_aux=True)
        loss = pred.abs().mean() + historical + model.partition_loss(waves, partitions[:, :3])
        loss.backward()
        for head in (model.motion, model.query, model.key, model.wave_update, model.flow_update, model.wind_update):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.abs().sum().item(), 0)

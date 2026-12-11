import unittest

import torch

from model.coupled_ocean_graph import CoupledOceanGraph


class CoupledOceanGraphTest(unittest.TestCase):
    def test_wave_state_matches_bulk_energy_and_preserves_physical_period(self):
        height, longitude = 6, 6
        ocean = torch.ones(height, longitude, dtype=torch.bool)
        coords = torch.cartesian_prod(10 + torch.arange(height) / 4, 120 + torch.arange(longitude) / 4)
        model = CoupledOceanGraph(ocean, coords.reshape(height, longitude, 2),
                                  (torch.zeros(8), torch.ones(8)), 1)
        data = torch.zeros(1, 1, height * longitude, 8)
        data[..., 2] = 4
        valid = torch.ones_like(data, dtype=torch.bool)
        partitions = torch.tensor([[300, 700, 9000], [400, 800, -9000], [0, 0, -32767]], dtype=torch.int16)
        partitions = partitions.expand(1, 1, height, longitude, 3, 3).clone()
        partitions[:, :, :2, :2, :, :] = -32767

        state, _, bulk, _ = model.history_states(data, valid, partitions)
        wave = state[:, :, 2:]
        torch.testing.assert_close(wave[:, :, :, :1].sum(2), bulk[:, :, :1])
        torch.testing.assert_close(wave[0, 0, :, 0, 3, 3], torch.tensor([0.36, 0.64, 0.]))
        torch.testing.assert_close(10 * wave[0, 0, :2, 1, 3, 3] / wave[0, 0, :2, 0, 3, 3],
                                   torch.tensor([7., 8.]))
        torch.testing.assert_close(wave[0, 0, :, 0, 0, 0], torch.tensor([1., 0., 0.]))
        target = torch.zeros_like(wave)
        target[:, :, :, 0] = torch.tensor([9., 16., 0.]).view(1, 1, 3, 1, 1) / 16
        self.assertLess(model.partition_loss(target, partitions).item(), 0.002)

        _, _, trace = model(data, valid, partitions, return_trace=True)
        route, survival, sources = trace[0]
        carried = model.transport(route, wave[:, 0, :, :1])
        self.assertLess(((survival - 1) * carried + sum(sources)).abs().max().item(), 0.002)

    def test_full_grid_keeps_current_and_bulk_wave_observations(self):
        height, longitude = 12, 14
        ocean = torch.ones(height, longitude, dtype=torch.bool)
        coords = torch.cartesian_prod(10 + torch.arange(height) / 4, 120 + torch.arange(longitude) / 4)
        model = CoupledOceanGraph(ocean, coords.reshape(height, longitude, 2),
                                  (torch.zeros(8), torch.ones(8)), 2)
        history = torch.zeros(1, 1, height, longitude, 8)
        history[..., 2] = 2.
        history[..., 4] = 1.
        history[..., 5] = 5.7
        history[..., ::2, 0] = 0.6
        history[..., 1::2, 0] = -0.6
        history = history.flatten(2, 3)
        valid = torch.ones_like(history, dtype=torch.bool)
        partitions = torch.tensor([[200, 950, 9000], [150, 1200, -9000], [50, 500, 0]],
                                  dtype=torch.int16).expand(1, 1, height, longitude, 3, 3)
        states, _, _, _ = model.history_states(history, valid, partitions)
        torch.testing.assert_close(states[:, 0, 1, :2], history[:, 0, :, :2].reshape(
            1, height, longitude, 2).movedim(-1, 1))
        outputs = model(history, valid, partitions)
        target = history.reshape(1, 1, height, longitude, 8).movedim(-1, 2).expand_as(outputs)
        torch.testing.assert_close(outputs[:, :, 3:6], target[:, :, 3:6])
        self.assertLess((outputs[:, 0, :2] - target[:, 0, :2]).abs().max().item(), 0.04)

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
        partitions = torch.tensor([[400, 700, 9000], [250, 800, -9000], [110, 1000, 2000]],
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
        for head in (model.motion, model.query, model.key, model.wave_update, model.flow_update,
                     model.wind_update, model.bulk_update):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.abs().sum().item(), 0)

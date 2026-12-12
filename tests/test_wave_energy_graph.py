import math
import unittest

import torch

from model.wave_energy_graph import WaveDistribution, WaveEnergyGraph


class WaveEnergyGraphTest(unittest.TestCase):
    def make_graph(self, ocean, **variant):
        rows, cols = ocean.shape
        coords = torch.cartesian_prod(35 + torch.arange(rows) / 4, 120 + torch.arange(cols) / 4)
        return WaveEnergyGraph(ocean, coords.reshape(rows, cols, 2), (torch.zeros(8), torch.ones(8)), 8, **variant)

    def test_closed_transport_conserves_each_moment_and_blocks_land(self):
        ocean = torch.ones(15, 18, dtype=torch.bool)
        ocean[[0, -1], :] = False
        ocean[:, [0, 7, -1]] = False
        model = self.make_graph(ocean)
        wave = torch.zeros(1, 3, 4, *ocean.shape)
        wave[:, :, :, 7, 3] = torch.tensor([1., 1.3, -1., 0.])
        features = torch.zeros(1, 3, model.width, *ocean.shape)
        current = torch.zeros(1, 2, *ocean.shape)
        current[:, 1] = 1
        route = model.make_distribution(wave, features, current)
        carried = model.transport(route, wave)

        torch.testing.assert_close(route.weights.sum(-1), torch.ones_like(route.weights[..., 0]))
        torch.testing.assert_close((carried * model.cell_area).sum((-2, -1)),
                                   (wave * model.cell_area).sum((-2, -1)))
        self.assertTrue((carried[..., 7:] == 0).all())
        self.assertTrue((carried[..., ~ocean] == 0).all())
        self.assertGreater(carried[..., 4:7].sum().item(), 0)

    def test_open_boundary_accounts_for_outgoing_energy(self):
        ocean = torch.ones(15, 18, dtype=torch.bool)
        model = self.make_graph(ocean)
        wave = torch.zeros(1, 3, 4, *ocean.shape)
        wave[:, :, :, 7, -1] = torch.tensor([1., 1., -1., 0.])
        features = torch.zeros(1, 3, model.width, *ocean.shape)
        route = model.make_distribution(wave, features, torch.zeros(1, 2, *ocean.shape))
        carried = model.transport(route, wave)

        exported_fraction = (route.weights * route.exits).sum(-1).unsqueeze(2)
        exported = (wave * model.cell_area * exported_fraction).sum((-2, -1))
        stored = (carried * model.cell_area).sum((-2, -1))
        torch.testing.assert_close(stored + exported, (wave * model.cell_area).sum((-2, -1)))
        self.assertTrue((exported[:, :, 0] > 0).all())
        self.assertTrue((carried[..., :9] == 0).all())

    def test_relative_growth_and_sources_account_for_wave_energy(self):
        ocean = torch.ones(15, 18, dtype=torch.bool)
        model = self.make_graph(ocean, redistribute=False, update_direction=False)
        with torch.no_grad():
            model.wave_update.bias[:3].fill_(20)
        empty = torch.zeros(1, 3, 4, *ocean.shape)
        features = torch.zeros(1, 3, model.width, *ocean.shape)
        wind = torch.zeros(1, 2, *ocean.shape)
        wind[:, 0] = 2
        updated, _, (seed, boundary) = model.update_waves(empty, empty, features, wind)
        torch.testing.assert_close(updated[:, :, :1], seed + boundary)
        self.assertGreater(seed[:, 0].min().item(), 0)
        self.assertEqual(seed[:, 1:].count_nonzero().item(), 0)
        self.assertEqual(boundary[..., 7, 8].count_nonzero().item(), 0)
        self.assertGreater(boundary[..., 0, 0].min().item(), 0)
        torch.testing.assert_close(updated[:, 0, 2, 7, 8], -updated[:, 0, 0, 7, 8])

        wave = empty.clone()
        wave[:, :, 0] = 1
        wave[:, :, 2] = -1
        for relative, grows in ((wind, True), (torch.zeros_like(wind), False)):
            updated, scale, sources = model.update_waves(wave, wave, features, relative)
            torch.testing.assert_close(updated[:, :, :1], scale * wave[:, :, :1] + sum(sources))
            self.assertEqual((scale[:, 0] > 1).all().item(), grows)
            self.assertTrue((scale[:, 1:] < 1).all())
            self.assertLessEqual(scale.max().item(), math.exp(0.25))
            if not grows:
                self.assertEqual(sources[0].count_nonzero().item(), 0)

    def test_transport_and_sources_can_turn_anchored_bulk_bearing(self):
        ocean = torch.ones(15, 18, dtype=torch.bool)
        model = self.make_graph(ocean)
        north = torch.zeros(1, 3, 4, *ocean.shape)
        north[:, 0, 0] = north[:, 0, 3] = 1
        east = torch.zeros_like(north)
        east[:, 0, 0] = east[:, 0, 2] = 1
        bulk = torch.zeros(1, 3, *ocean.shape)
        bulk[:, 0], bulk[:, 2] = 0.7, 1
        features = torch.zeros(1, 5, model.width, *ocean.shape)
        for residual in (torch.zeros_like(east), east - north):
            updated = model.advance_bulk(bulk, east, north, features, wave_residual=residual)
            torch.testing.assert_close(updated[:, :1], bulk[:, :1])
            torch.testing.assert_close(updated[:, 1:], torch.full_like(updated[:, 1:], math.sqrt(0.5)))

        opposing = east.clone()
        opposing[:, 1, 0], opposing[:, 1, 2] = 0.9, -0.9
        updated = model.advance_bulk(bulk, opposing, opposing, features, wave_residual=torch.zeros_like(opposing))
        torch.testing.assert_close(updated, bulk)

    def test_turn_loss_wraps_bearings_and_requires_consecutive_observations(self):
        rows, cols = 3, 4
        model = self.make_graph(torch.ones(rows, cols, dtype=torch.bool))
        history = torch.zeros(1, 1, rows * cols, 8)
        target = torch.zeros(1, 2, 8, rows, cols)
        angles = torch.tensor([179., -179., -165.]).deg2rad()
        direction = torch.stack((angles.sin(), angles.cos()), dim=1)
        history[..., 3:5] = direction[0]
        target[:, :, 3:5] = direction[1:, :, None, None]
        forecast = target.clone()
        forecast[:, :, 3:5] = direction[0, :, None, None]
        observed = torch.ones_like(history, dtype=torch.bool)
        valid = torch.ones_like(target, dtype=torch.bool)
        expected = (math.sin(math.radians(1)) + math.sin(math.radians(7))) / 2
        self.assertAlmostEqual(model.turn_loss(forecast, target, valid, history, observed).item(), expected, places=6)
        self.assertEqual(model.turn_loss(target, target, valid, history, observed).item(), 0)
        valid[:, 0, 3] = False
        self.assertEqual(model.turn_loss(forecast, target, valid, history, observed).item(), 0)

    def test_step_checkpointing_preserves_forecasts_and_gradients(self):
        torch.manual_seed(42)
        rows, cols = 8, 10
        model = self.make_graph(torch.ones(rows, cols, dtype=torch.bool))
        history = torch.rand(1, 5, rows * cols, 8)
        observed = torch.ones_like(history, dtype=torch.bool)
        packed = torch.tensor([[200, 600, -9000], [130, 900, 2000], [70, 1100, 9000]], dtype=torch.int16)
        packed = packed.expand(1, 5, rows, cols, 3, 3)

        def forecast_and_gradients(checkpoint_steps):
            model.zero_grad(set_to_none=True)
            outputs = model(history, observed, packed, train_aux=True, checkpoint_steps=checkpoint_steps)
            sum(value.square().mean() for value in outputs).backward()
            return tuple(value.detach() for value in outputs), tuple(p.grad for p in model.parameters())

        expected = forecast_and_gradients(False)
        actual = forecast_and_gradients(True)
        torch.testing.assert_close(actual, expected)

    def test_missing_swell_bearings_keep_boundary_gradients_bounded(self):
        torch.manual_seed(42)
        rows, cols = 12, 14
        model = self.make_graph(torch.ones(rows, cols, dtype=torch.bool))
        history = torch.zeros(1, 5, rows * cols, 8)
        history[..., 2], history[..., 4], history[..., 5], history[..., 6] = 4., 1., 8., 5.
        observed = torch.ones_like(history, dtype=torch.bool)
        packed = torch.tensor([[230, 700, 0], [180, 0, -32767], [0, 0, -32767]], dtype=torch.int16)
        packed = packed.expand(1, 5, rows, cols, 3, 3)
        _, moments, _ = model(history, observed, packed, train_aux=True, checkpoint_steps=True)
        gradient, = torch.autograd.grad(moments[:, -1, 1:, 2:4].mean(), model.wave_update.bias)
        self.assertTrue(gradient.isfinite().all())
        self.assertLess(gradient.abs().max().item(), 1.)

    def test_eight_step_forecast_and_backward_for_each_variant(self):
        torch.manual_seed(42)
        rows, cols = 15, 18
        ocean = torch.ones(rows, cols, dtype=torch.bool)
        ocean[:2, :2] = False
        data = torch.rand(2, 5, rows * cols, 8)
        observed = torch.ones_like(data, dtype=torch.bool)
        packed = torch.tensor([[200, 600, -9000], [130, 900, 2000], [70, 1100, 9000]], dtype=torch.int16)
        packed = packed.expand(2, 5, rows, cols, 3, 3).clone()
        packed[:, :, 3:5, 3:5, 2] = -32767
        targets = packed[:, -1:].expand(-1, 8, -1, -1, -1, -1)
        for redistribute, direction in ((False, False), (True, False), (True, True)):
            with self.subTest(redistribute=redistribute, direction=direction):
                model = self.make_graph(ocean, redistribute=redistribute, update_direction=direction)
                prediction, waves, historical = model(data, observed, packed, train_aux=True)
                self.assertEqual(prediction.shape, (2, 8, 8, rows, cols))
                self.assertTrue((prediction[..., ~ocean] == 0).all())
                self.assertTrue(torch.isfinite(prediction).all())
                with torch.no_grad():
                    replay, _, trace = model(data, observed, packed, return_trace=True)
                    torch.testing.assert_close(replay, prediction)
                    prior = model.history_states(data, observed, packed)[0][:, -1, 2:, :1]
                    for step, (route, scale, sources) in enumerate(trace):
                        self.assertEqual(isinstance(route, WaveDistribution), redistribute)
                        prior = scale * model.transport(route, prior) + sum(sources)
                        torch.testing.assert_close(prior, waves[:, step, :, :1])
                    swapped = model(data, observed, packed[..., [0, 2, 1], :])
                    torch.testing.assert_close(swapped, prediction, rtol=1e-4, atol=1e-5)
                loss = prediction.abs().mean() + historical + model.partition_loss(waves, targets)
                if direction:
                    target = data[:, :1].reshape(2, 1, rows, cols, 8).movedim(-1, 2).expand_as(prediction)
                    loss = loss + model.turn_loss(prediction, target, torch.ones_like(target, dtype=torch.bool),
                                                  data, observed)
                loss.backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                for head in (model.motion, model.query, model.key, model.wave_update, model.bulk_update):
                    self.assertGreater(head.weight.grad.abs().sum().item(), 0)
                if direction:
                    self.assertGreater(model.turn_update.weight.grad.abs().sum().item(), 0)

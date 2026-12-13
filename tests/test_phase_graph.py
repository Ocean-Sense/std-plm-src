import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from model.full_history_graph import FullHistoryGraph
from model.phase_graph import PhaseGraph, rotate
from scripts.train_ocean_correctors import load_phase_backbone


class PhaseGraphTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        h, w = 6, 8
        coords = torch.cartesian_prod(torch.linspace(5, 45, h), 120 + torch.arange(w) / 4).reshape(h, w, 2)
        wet = torch.ones(h, w, dtype=torch.bool)
        wet[0, 0] = False
        norms = torch.arange(8).float() / 30, torch.linspace(.2, 1., 8)
        self.base = FullHistoryGraph(wet, coords, norms, 8)
        self.model = PhaseGraph(self.base, coords)
        x = torch.rand(1, 25, h*w, 8)
        x[..., 2] += 4
        x[..., 5] += 6
        fields = torch.tensor([[150, 600, -1000], [80, 900, -5000], [70, 850, 2000]], dtype=torch.int16)
        self.inputs = x, torch.ones_like(x, dtype=torch.bool), fields.expand(1, 25, h, w, 3, 3)

    def test_causal_issue_reference_and_fixed_scalar_fields(self):
        m = self.model
        lengths = []
        original = m.read

        def record(bank, lead):
            lengths.append((len(bank), lead))
            return original(bank, lead)

        with torch.no_grad():
            baseline = self.base(*self.inputs)
            with patch.object(m, 'read', side_effect=record):
                pred, directions, shares, refs = m(*self.inputs, train_aux=True)
            self.assertEqual([n for n, _ in lengths], [25] + [n for i in range(1, 8) for n in (25, 25+i)])
            self.assertTrue(torch.equal(pred[:, :, [2, 5, 6, 7]], baseline[:, :, [2, 5, 6, 7]]))
            self.assertTrue((pred[..., 0, 0] == 0).all())
            torch.testing.assert_close(shares.sum(2), m.base.wet.expand_as(shares.sum(2)).float())
            x, valid, packed = self.inputs
            swapped = m(x, valid, packed[..., [0, 2, 1], :])
            torch.testing.assert_close(pred, swapped, atol=1e-4, rtol=1e-4)
            m.current_step.bias[3:].add_(3)
            altered, _, _, refs2 = m(*self.inputs, train_aux=True)
            torch.testing.assert_close(refs, refs2)
            self.assertGreater((pred[:, :, :2] - altered[:, :, :2]).abs().max().item(), 1e-4)
            x[:, 0, :, :2] += .75
            new = m(*self.inputs, train_aux=True)[3]
            self.assertGreater((new[:, -1] - refs[:, -1]).abs().max().item(), 1e-6)

    def test_phase_losses_and_gradients(self):
        m = self.model
        x, valid, packed = self.inputs
        outputs = m(x, valid, packed, train_aux=True, checkpoint_steps=True)
        with torch.no_grad():
            torch.testing.assert_close(outputs[0], m(x, valid, packed))
        labels = packed[:, :8]
        loss = m.objective(outputs, torch.rand_like(outputs[0]), torch.ones_like(outputs[0], dtype=torch.bool),
                           x, valid, labels)
        original = m.partition_losses(*outputs[1:3], labels)
        swap = m.partition_losses(*outputs[1:3], labels[..., [0, 2, 1], :])
        torch.testing.assert_close(original, swap)
        loss.backward()
        for name, param in m.named_parameters():
            if name.startswith("base."):
                self.assertFalse(param.requires_grad)
                self.assertIsNone(param.grad)
            else:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(param.grad.isfinite().all(), name)
                self.assertGreater(param.grad.abs().sum().item(), 0, name)
        self.assertTrue((m.age_bias.grad[-1].abs().sum(0) > 0).all())

    def test_latitude_reference_and_shortest_turn(self):
        m = self.model
        delta = torch.zeros(1, 25, 2, 6, 8)
        delta[:, -1, 0] = .1
        weights = torch.zeros(1, 25, 6, 8)
        weights[:, -1] = 1
        paired = torch.ones(1, 24, 6, 8, dtype=torch.bool)
        direct = torch.zeros(1, 8, 6, 8)
        ref, angle, _ = m.current_reference(direct, weights, delta, paired, torch.zeros_like(delta[:, 0]), 0)
        self.assertGreater(angle[0, 0, -1, 0].item(), angle[0, 0, 0, 0].item())
        self.assertTrue((ref[:, 1] < 0).all())
        deg = torch.tensor([179., -179.]).deg2rad()
        bearings = torch.stack((deg.sin(), deg.cos()), 1).view(2, 2, 1, 1)
        turn = self.base.signed_turn(bearings[:1], bearings[1:])
        self.assertAlmostEqual(turn.rad2deg().item(), 2, places=4)
        torch.testing.assert_close(rotate(bearings[:1], turn), bearings[1:])

    def test_switch_reassigns_bearing_without_changing_energy(self):
        m = self.model
        m.train()
        self.assertFalse(m.base.training)
        with torch.no_grad():
            baseline = self.base(*self.inputs)
            # Give the wind sea and swells opposing contributions to the competition.
            m.wave_step.weight[2].zero_()
            m.wave_step.weight[2, 20] = 80
            m.wave_step.bias[3] = -20
            m.bulk_gate.bias.fill_(15)
            a, _, shares, _ = m(*self.inputs, train_aux=True)
            m.wave_step.weight[2, 20] = -80
            b, _, switched, _ = m(*self.inputs, train_aux=True)
            self.assertGreater((switched - shares).abs().max().item(), .8)
            self.assertGreater((a[:, :, 3:5] - b[:, :, 3:5]).abs().max().item(), .5)
            for result in (a, b):
                self.assertTrue(torch.equal(result[:, :, 2], baseline[:, :, 2]))
                self.assertTrue(torch.equal(result[:, :, 6:], baseline[:, :, 6:]))

    def test_reference_integrates_observed_rotation_without_predicted_steps(self):
        m = self.model
        with torch.no_grad():
            m.phase.weight.zero_()
            m.phase.bias.zero_()
        angle = m.latitude * (torch.pi / 2)
        initial = torch.zeros(1, 2, 6, 8)
        initial[:, 0] = .1
        changes = torch.stack([rotate(initial, -t * angle) for t in range(24, -1, -1)], 1)
        ref, _, _ = m.current_reference(torch.zeros(1, 8, 6, 8), torch.full((1, 25, 6, 8), .04),
                                        changes, torch.ones(1, 24, 6, 8, dtype=torch.bool),
                                        torch.zeros_like(initial), 7)
        expected = sum(rotate(initial, t * angle) for t in range(1, 9))
        torch.testing.assert_close(ref, expected, rtol=1e-5, atol=1e-6)

    def test_missing_data_fallback_and_backbone_check(self):
        m = self.model
        x, valid, packed = self.inputs
        missing = torch.full_like(packed, -32767)
        valid.zero_()
        with torch.no_grad():
            baseline = self.base(x, valid, missing)
            output = m(x, valid, missing, train_aux=True)
            self.assertTrue(output[0].isfinite().all())
            torch.testing.assert_close(output[0][:, :, :2], baseline[:, :, :2])
            total = m.objective(output, baseline, torch.zeros_like(baseline, dtype=torch.bool),
                                x, valid, missing[:, :8])
            self.assertEqual(total.item(), 0)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            config = dict(stage="coupled-graph-full-history", wave_state_version=7, run_id="source",
                          training="train", partitions="waves", leads_hours=[3*i for i in range(1, 9)])
            (path / "config.json").write_text(json.dumps(config))
            torch.save(dict(best=dict(epoch=27, run_id="source", model=self.base.state_dict())), path / "last.pth")
            self.assertEqual(load_phase_backbone(self.base, path / "last.pth", config)["epoch"], 27)
            with self.assertRaises(ValueError):
                load_phase_backbone(self.base, path / "last.pth", dict(config, training="other"))

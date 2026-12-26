"""Run on CPU with python -m training.check from the repository root."""
import json
import math
from pathlib import Path
import unittest

import numpy as np
import torch

from . import alignment, objectives, prompts


class TrainingChecks(unittest.TestCase):
    def test_counts(self):
        data = json.loads(Path(__file__).with_name("counts.json").read_bytes())
        totals = data["span_train"]
        self.assertEqual(sum(totals.values()), 68011)
        self.assertEqual(sum(data["span_selection"].values()), 3791)
        self.assertEqual(len(data["train_derivatives_by_writer"]), 15)
        self.assertEqual(set(data["train_by_language"]), set(prompts.LANG))
        for role, count in totals.items():
            self.assertEqual(sum(row[role] for row in data["train_by_language"].values()), count)
            self.assertEqual(sum(data["train_by_operation"][role].values()), count)
            if role != "draft":
                self.assertEqual(sum(row[role] for row in data["train_derivatives_by_writer"].values()), count)

    def test_prompts(self):
        self.assertEqual(len(prompts.OPS), 14)
        for lang in prompts.LANG:
            for operation in prompts.OPS:
                self.assertIn(prompts.OPS[operation], prompts.question(lang, operation))
            text = prompts.independent_request(lang, "Instruction", "Notes", 150)
            self.assertIn("150", text)
            self.assertTrue(text.endswith("Notes"))

    def test_trace(self):
        for a, b, expected in [
            ("ab", "acb", [0, 1, 0]), ("acb", "ab", [0, 1]),
            ("abc", "ab", [0, 1]), ("猫犬", "猫鳥", [0, 1]),
            ("abc", "abc", [0, 0, 0]),
        ]:
            marks, _, distance = alignment.trace(a, b)
            self.assertEqual(marks.tolist(), expected)
            self.assertEqual(distance, sum(expected))
        self.assertEqual(alignment.token_labels(2, 3, [0, 1, 0]).tolist(), [0, 2, 0, -100])

    def test_spans(self):
        self.assertEqual(objectives.window_targets(np.arange(3), np.eye(3, dtype=int)), (7, 1))
        s, t, m = torch.zeros(1, 15), torch.zeros(1, 3, 3), torch.zeros(1, 2)
        y = torch.tensor([7])
        self.assertAlmostEqual(objectives.span_loss(s, y).item(), math.log(15), places=5)
        loss = objectives.span_loss(s, y, t, torch.tensor([[0, 2, -100]]), m, torch.tensor([1]))
        self.assertAlmostEqual(loss.item(), math.log(15 * 3 * 2), places=5)

    def test_paired_losses(self):
        z = torch.zeros(2, 3, requires_grad=True)
        token = torch.zeros(2, 3, 3, requires_grad=True)
        doc = objectives.document_loss(z, torch.tensor([0, 2]), token,
                                      torch.tensor([[0, -100, -100], [0, 2, -100]]),
                                      torch.tensor([1, 2]), batch_size=2)
        self.assertAlmostEqual(doc.item(), 1.2 * math.log(3), places=5)
        doc.backward()
        self.assertEqual(token.grad[:, 2].abs().sum().item(), 0.0)
        for rows in (2, 3):
            pair = torch.zeros(rows, 3, requires_grad=True)
            loss = objectives.crop_loss(pair)
            self.assertAlmostEqual(loss.item(), (0.2 * math.log1p(math.e) + 0.1 * math.log(2)) / 6)
            loss.backward()
            self.assertLess(pair.grad[1, 2].item(), 0.0)
            self.assertGreater(pair.grad[0, 2].item(), 0.0)


if __name__ == "__main__":
    unittest.main()

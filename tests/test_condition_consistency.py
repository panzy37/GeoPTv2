import unittest

import torch

from utils.condition_consistency import ConditionConsistencyRegularizer


class ConditionConsistencyTests(unittest.TestCase):
    def test_zero_noise_keeps_condition_unchanged(self):
        regularizer = ConditionConsistencyRegularizer("nasa", noise_scale=0.0, target="latent")
        cond = torch.randn(2, 1, 2)
        perturbed, delta = regularizer.perturb_condition(cond)
        self.assertTrue(torch.allclose(perturbed, cond))
        self.assertTrue(torch.allclose(delta, torch.zeros_like(delta)))

    def test_forward_returns_scalar_loss_and_stats(self):
        regularizer = ConditionConsistencyRegularizer("hull", noise_scale=0.02, target="both")
        reference_hidden = torch.randn(1, 8, 16)
        perturbed_hidden = torch.randn(1, 8, 16)
        reference_out = torch.randn(1, 8, 4)
        perturbed_out = torch.randn(1, 8, 4)
        delta_cond = torch.randn(1, 1, 1) * 0.02
        loss, stats = regularizer(
            reference_hidden=reference_hidden,
            reference_out=reference_out,
            perturbed_hidden=perturbed_hidden,
            perturbed_out=perturbed_out,
            delta_cond=delta_cond,
        )
        self.assertEqual(loss.ndim, 0)
        self.assertIn("condition_consistency", stats)
        self.assertIn("condition_consistency_latent", stats)
        self.assertIn("condition_consistency_output", stats)
        self.assertIn("condition_perturb_norm", stats)
        self.assertGreaterEqual(stats["condition_perturb_norm"].item(), 0.0)


if __name__ == "__main__":
    unittest.main()

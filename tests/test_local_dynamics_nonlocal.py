import unittest

import torch

from layers.local_dynamics_nonlocal import LocalDynamicsNonLocal


class LocalDynamicsNonLocalTest(unittest.TestCase):
    def test_zero_init_keeps_prompt(self):
        module = LocalDynamicsNonLocal(
            point_dim=7,
            cond_dim=3,
            prompt_dim=4,
            hidden_dim=16,
            non_local_context=4,
            non_local_reduction=2,
            cond_scale=1.0,
        )
        x = torch.randn(2, 10, 7)
        cond = torch.randn(2, 1, 3)
        base_prompt = torch.randn(2, 10, 4)

        def prompt_builder(_x, _cond):
            return base_prompt

        prompt, local_cond, stats = module(
            point_features=x,
            cond=cond,
            base_prompt=base_prompt,
            prompt_builder=prompt_builder,
            return_stats=True,
        )
        self.assertTrue(torch.allclose(prompt, base_prompt, atol=1e-6, rtol=1e-6))
        self.assertEqual(tuple(local_cond.shape), (2, 10, 3))
        self.assertIn("local_dynamics_delta_cond_l2", stats)


if __name__ == "__main__":
    unittest.main()

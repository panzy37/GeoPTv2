import unittest

import torch

from layers.output_residual_head import ZeroInitOutputResidualHead


class OutputResidualHeadTests(unittest.TestCase):
    def test_zero_init_residual_head_outputs_zero(self):
        head = ZeroInitOutputResidualHead(
            hidden_dim=16,
            point_dim=7,
            prompt_dim=4,
            case_dim=2,
            out_dim=3,
            residual_hidden_dim=32,
        )
        hidden = torch.randn(2, 5, 16)
        point_feats = torch.randn(2, 5, 7)
        prompt = torch.randn(2, 5, 4)
        case_cond = torch.randn(2, 5, 2)
        delta = head(hidden, point_feats, prompt, case_cond, return_delta=True)
        self.assertEqual(tuple(delta.shape), (2, 5, 3))
        self.assertTrue(torch.allclose(delta, torch.zeros_like(delta)))

    def test_residual_head_validates_shapes(self):
        head = ZeroInitOutputResidualHead(
            hidden_dim=8,
            point_dim=3,
            prompt_dim=4,
            case_dim=1,
            out_dim=2,
            residual_hidden_dim=16,
        )
        hidden = torch.randn(1, 4, 8)
        point_feats = torch.randn(1, 4, 3)
        prompt = torch.randn(1, 4, 4)
        case_cond = torch.randn(1, 4, 2)
        with self.assertRaises(ValueError):
            head(hidden, point_feats, prompt, case_cond, return_delta=True)


if __name__ == "__main__":
    unittest.main()

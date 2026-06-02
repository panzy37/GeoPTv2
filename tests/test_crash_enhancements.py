import unittest

import torch

from utils.crash_enhancements import CrashAngleBucketHead, CrashAuxiliaryRegularizer, CrashTargetTransform


class CrashEnhancementTests(unittest.TestCase):
    def test_log1p_transform_roundtrip(self):
        transform = CrashTargetTransform(mode="log1p", eps=1e-6)
        x = torch.rand(2, 5, 1) * 10.0
        y = transform.decode(transform.encode(x))
        self.assertTrue(torch.allclose(x, y, atol=1e-5, rtol=1e-5))

    def test_sqrt_transform_roundtrip(self):
        transform = CrashTargetTransform(mode="sqrt", eps=1e-6)
        x = torch.rand(2, 5, 1) * 10.0
        y = transform.decode(transform.encode(x))
        self.assertTrue(torch.allclose(x, y, atol=1e-5, rtol=1e-5))

    def test_angle_bucket_head_zero_init_outputs_zero_delta(self):
        head = CrashAngleBucketHead(
            hidden_dim=16,
            out_dim=1,
            bucket_deg=10.0,
            bucket_embed_dim=8,
            head_hidden_dim=32,
            zero_init=True,
        )
        hidden = torch.randn(2, 6, 16)
        cond = torch.tensor([[[5.0]], [[-12.0]]], dtype=torch.float)
        delta = head(hidden, cond, return_delta=True)
        self.assertTrue(torch.allclose(delta, torch.zeros_like(delta)))

    def test_aux_regularizer_returns_scalar_terms(self):
        reg = CrashAuxiliaryRegularizer(
            hotspot_quantile=0.8,
            hotspot_boost=2.0,
            hotspot_weight=1e-2,
            nonneg_weight=1e-3,
            use_huber=True,
        )
        pred = torch.rand(2, 16, 1)
        target = torch.rand(2, 16, 1)
        total, stats = reg(pred, target)
        self.assertEqual(total.ndim, 0)
        self.assertIn("crash_hotspot_loss", stats)
        self.assertIn("crash_nonneg_loss", stats)
        self.assertIn("crash_aux_total", stats)


if __name__ == "__main__":
    unittest.main()

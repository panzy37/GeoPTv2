import os
import tempfile
import types
import unittest

import torch
import torch.nn as nn

from ttc.lowrank_correction import TestTimeLowRankCorrection
from ttc.utils import GeoPTTTLCCodec, load_basis


class DummyBlock(nn.Module):
    def __init__(self, hidden_dim, out_dim=None):
        super().__init__()
        self.hidden = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, out_dim) if out_dim is not None else None

    def forward(self, x):
        x = torch.tanh(self.hidden(x))
        if self.out is not None:
            return self.out(x)
        return x


class DummyBackbone(nn.Module):
    def __init__(self, input_dim=9, hidden_dim=8, out_dim=2):
        super().__init__()
        self.args = types.SimpleNamespace(
            n_hidden=hidden_dim,
            geotype="unstructured",
            checkpoint=0,
            unified_pos=False,
        )
        self.preprocess = nn.Linear(input_dim, hidden_dim)
        self.placeholder = nn.Parameter(torch.zeros(hidden_dim))
        self.blocks = nn.ModuleList([DummyBlock(hidden_dim), DummyBlock(hidden_dim), DummyBlock(hidden_dim, out_dim)])

    def forward(self, x, fx):
        hidden = self.preprocess(torch.cat((x, fx), dim=-1))
        hidden = hidden + self.placeholder[None, None, :]
        for block in self.blocks:
            hidden = block(hidden)
        return hidden


class DummyExp(object):
    def __init__(self):
        self.args = types.SimpleNamespace(
            dynamics="nasa",
            geotype="unstructured",
            checkpoint=0,
            fun_dim=3,
            normalize=0,
            ttlc_mode="hidden_anchor",
            ttlc_anchor_count=4,
            ttlc_interp_k=2,
        )
        self.model = DummyBackbone(input_dim=9, hidden_dim=8, out_dim=2)
        self.prompt_adapter = None
        self.condition_adapter = None
        self.dataset = types.SimpleNamespace()

    def _build_prompt(self, pos, cond):
        return torch.zeros(pos.shape[0], pos.shape[1], 3, dtype=pos.dtype, device=pos.device)


class TTCModuleTests(unittest.TestCase):
    def test_codec_latent_shape(self):
        exp = DummyExp()
        codec = GeoPTTTLCCodec(exp)
        batch = (
            torch.randn(2, 12, 3),
            torch.randn(2, 12, 3),
            torch.randn(2, 1, 2),
            torch.randn(2, 12, 2),
        )
        latent = codec.encode_case(batch)
        self.assertEqual(tuple(latent.shape), (2, 32))

    def test_basis_load_and_steps_zero_identity(self):
        exp = DummyExp()
        batch = (
            torch.randn(1, 10, 3),
            torch.randn(1, 10, 3),
            torch.randn(1, 1, 2),
            torch.randn(1, 10, 2),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            basis_path = os.path.join(tmpdir, "basis.pt")
            torch.save(
                {
                    "mean": torch.zeros(32),
                    "basis": torch.randn(32, 4),
                    "rank": 4,
                    "task": "nasa",
                    "ttlc_mode": "hidden_anchor",
                },
                basis_path,
            )
            payload = load_basis(basis_path)
            self.assertEqual(tuple(payload["basis"].shape), (32, 4))

            ttc = TestTimeLowRankCorrection(
                exp=exp,
                basis_path=basis_path,
                steps=0,
                lr=0.1,
                lambda_cons=1.0,
                lambda_smooth=0.1,
                lambda_prox=1e-3,
                view_subsample_ratio=0.5,
                view_subsample_points=6,
                smooth_k=4,
                smooth_subsample=8,
            )
            result = ttc.refine(batch)
            self.assertTrue(torch.allclose(result["pred_before"], result["pred_after"]))
            self.assertEqual(len(result["loss_trace"]), 0)

    def test_ttc_updates_alpha_without_nan(self):
        exp = DummyExp()
        batch = (
            torch.randn(1, 14, 3),
            torch.randn(1, 14, 3),
            torch.randn(1, 1, 2),
            torch.randn(1, 14, 2),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            basis_path = os.path.join(tmpdir, "basis.pt")
            torch.save(
                {
                    "mean": torch.zeros(32),
                    "basis": torch.randn(32, 4),
                    "rank": 4,
                    "task": "nasa",
                    "ttlc_mode": "hidden_anchor",
                },
                basis_path,
            )
            ttc = TestTimeLowRankCorrection(
                exp=exp,
                basis_path=basis_path,
                steps=3,
                lr=0.05,
                lambda_cons=0.0,
                lambda_smooth=1.0,
                lambda_prox=1e-3,
                view_subsample_ratio=0.5,
                view_subsample_points=8,
                smooth_k=4,
                smooth_subsample=8,
            )
            result = ttc.refine(batch)
            self.assertTrue(torch.isfinite(result["pred_after"]).all())
            self.assertTrue(torch.isfinite(result["alpha"]).all())
            self.assertFalse(torch.allclose(result["pred_before"], result["pred_after"]))
            self.assertEqual(result["alpha"].shape[-1], 4)


if __name__ == "__main__":
    unittest.main()

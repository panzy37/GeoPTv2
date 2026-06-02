import unittest

import torch

from layers.parity_head import ZeroInitParityHead
from layers.prompt_calibrator import ZeroInitPromptCalibrator
from utils.condition_frame import build_condition_frame, rotate_prompt


class PhysicsAlignmentTests(unittest.TestCase):
    def test_prompt_calibrator_zero_init_is_identity(self):
        calibrator = ZeroInitPromptCalibrator(point_dim=7, cond_dim=1, hidden_dim=16, max_log_scale=0.4)
        x = torch.randn(2, 8, 7)
        cond = torch.randn(2, 1, 1)
        prompt = torch.randn(2, 8, 4)
        out = calibrator(x, cond, prompt)
        self.assertTrue(torch.allclose(out, prompt, atol=1e-6, rtol=1e-6))

    def test_condition_frame_rotates_prompt_direction_to_local_x(self):
        cond = torch.tensor([[[30.0]]], dtype=torch.float)
        rotation = build_condition_frame(cond, "crash", dtype=torch.float, device=cond.device)
        angle = cond[:, :, :1]
        prompt = torch.cat(
            [
                torch.cos(torch.pi * angle / 180.0),
                torch.zeros_like(angle),
                torch.sin(torch.pi * angle / 180.0),
                torch.ones_like(angle),
            ],
            dim=-1,
        )
        prompt = prompt.repeat(1, 4, 1)
        rotated = rotate_prompt(prompt, rotation)
        target = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float)[None, None, :].repeat(1, 4, 1)
        self.assertTrue(torch.allclose(rotated[:, :, :3], target, atol=1e-5, rtol=1e-5))

    def test_parity_head_zero_init_outputs_zero(self):
        head = ZeroInitParityHead(hidden_dim=16, out_dim=4, head_hidden_dim=32)
        hidden = torch.randn(2, 7, 16)
        signed = torch.tensor([[[-5.0]], [[12.0]]], dtype=torch.float)
        delta = head(hidden, signed, return_delta=True)
        self.assertTrue(torch.allclose(delta, torch.zeros_like(delta), atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()

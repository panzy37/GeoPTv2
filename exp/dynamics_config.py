from __future__ import annotations

from typing import Callable, Optional

import torch

from utils.prompt_fields import build_heuristic_prompt, canonicalize_dynamics
from utils.variational_prompt import VariationalPromptBuilder


def get_prompt_builder(dynamics_config: str, args: Optional[object] = None) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """
    Returns a prompt builder following the original GeoPT interface:
        prompt_builder(x, cond) -> prompt field v(x)

    prompt_mode = manual:
        keep the existing hand-crafted prompt logic unchanged.
    prompt_mode = variational:
        replace the manual prompt with a graph-based variational prompt.
    """
    dynamics = canonicalize_dynamics(dynamics_config)
    prompt_mode = getattr(args, "prompt_mode", "manual") if args is not None else "manual"

    if prompt_mode == "manual":
        return lambda x, cond: build_heuristic_prompt(x, cond, dynamics, args)
    if prompt_mode == "variational":
        return VariationalPromptBuilder(dynamics, args)
    raise ValueError(f"Unsupported prompt_mode: {prompt_mode}")


def get_direction(dynamics_config: str, args: Optional[object] = None) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    return get_prompt_builder(dynamics_config, args)

import torch

from utils.dtchull_physics import DTCHullPhysicsRegularizer


def test_dtchull_wall_bc_zero_for_tangential_surface_flow():
    regularizer = DTCHullPhysicsRegularizer(surface_eps=1e-6, wall_weight=1.0, global_weight=0.0)

    x = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.5, 0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0, 0.5, 0.0, 1.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    out = torch.tensor(
        [
            [
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.2, 0.0, 0.0],
                [0.0, -0.2, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    y = out.clone()

    loss, stats = regularizer(x, out, y)
    assert torch.allclose(loss, out.new_tensor(0.0))
    assert torch.allclose(stats["dtchull_wall_bc"], out.new_tensor(0.0))


def test_dtchull_wall_bc_positive_for_penetrating_surface_flow():
    regularizer = DTCHullPhysicsRegularizer(surface_eps=1e-6, wall_weight=1.0, global_weight=0.0)

    x = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.5, 0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0, 0.5, 0.0, 1.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    out = torch.tensor(
        [
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.2, 0.0, 0.0],
                [0.0, -0.2, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    y = out.clone()

    loss, stats = regularizer(x, out, y)
    assert loss.item() > 0
    assert stats["dtchull_wall_bc"].item() > 0

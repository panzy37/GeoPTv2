import types
import unittest

import torch
import torch.nn as nn

from layers.condition_adapter import ZeroInitConditionAdapter
from models.geopt_adapter_wrapper import GeoPTWithConditionAdapter
from utils.feature_pack import (
    BC_TYPE_DIM,
    combine_condition_feature_groups,
    get_condition_feature_dim,
    get_hierarchical_condition_dims,
    pack_condition_feature_groups,
    pack_condition_features,
    resolve_hierarchical_adapter_roles,
)


class DummyBlock(nn.Module):
    def __init__(self, hidden_dim, out_dim=None):
        super().__init__()
        self.hidden = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, out_dim) if out_dim is not None else None

    def forward(self, x):
        x = self.hidden(x)
        if self.out is not None:
            return self.out(x)
        return x


class DummyBackbone(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=16, out_dim=4, n_blocks=4):
        super().__init__()
        self.args = types.SimpleNamespace(
            n_hidden=hidden_dim,
            geotype="unstructured",
            checkpoint=0,
            unified_pos=False,
        )
        self.preprocess = nn.Linear(input_dim, hidden_dim)
        self.placeholder = nn.Parameter(torch.zeros(hidden_dim))
        self.blocks = nn.ModuleList(
            [DummyBlock(hidden_dim) for _ in range(n_blocks - 1)] + [DummyBlock(hidden_dim, out_dim=out_dim)]
        )

    def forward(self, x, fx):
        if fx is not None:
            hidden = self.preprocess(torch.cat((x, fx), dim=-1))
        else:
            hidden = self.preprocess(x)
        hidden = hidden + self.placeholder[None, None, :]
        for block in self.blocks:
            hidden = block(hidden)
        return hidden


class ConditionAdapterTests(unittest.TestCase):
    def test_pack_condition_features_shape(self):
        args = types.SimpleNamespace(dynamics="nasa", condition_feature_mode="basic")
        pos = torch.randn(2, 5, 3)
        cond = torch.randn(2, 1, 2)
        prompt = torch.randn(2, 5, 4)
        packed = pack_condition_features({"pos": pos, "cond": cond, "prompt": prompt}, args)
        expected_dim = 4 + 3 + 1 + 1 + BC_TYPE_DIM + 2
        self.assertEqual(tuple(packed.shape), (2, 5, expected_dim))

    def test_missing_features_are_zero_filled(self):
        args = types.SimpleNamespace(dynamics="nasa", condition_feature_mode="basic")
        pos = torch.randn(1, 4, 3)
        cond = torch.randn(1, 1, 2)
        prompt = torch.randn(1, 4, 4)
        packed = pack_condition_features({"pos": pos, "cond": cond, "prompt": prompt}, args)
        normal = packed[:, :, 4:7]
        curvature = packed[:, :, 7:8]
        phase = packed[:, :, 8:9]
        bc_type = packed[:, :, 9 : 9 + BC_TYPE_DIM]
        self.assertTrue(torch.allclose(normal, torch.zeros_like(normal)))
        self.assertTrue(torch.allclose(curvature, torch.zeros_like(curvature)))
        self.assertTrue(torch.allclose(phase, torch.zeros_like(phase)))
        self.assertTrue(torch.allclose(bc_type, torch.zeros_like(bc_type)))

    def test_enhanced_nasa_features_expand_dim_and_are_not_all_zero(self):
        args = types.SimpleNamespace(dynamics="nasa", condition_feature_mode="enhanced")
        pos = torch.randn(1, 6, 3)
        cond = torch.randn(1, 1, 2)
        prompt = torch.randn(1, 6, 4)
        packed = pack_condition_features({"pos": pos, "cond": cond, "prompt": prompt}, args)
        self.assertEqual(packed.shape[-1], 4 + 3 + 1 + 1 + BC_TYPE_DIM + 2 + 7)
        enhanced = packed[:, :, -7:]
        self.assertGreater(torch.abs(enhanced).sum().item(), 0.0)

    def test_enhanced_hull_features_include_surface_terms(self):
        args = types.SimpleNamespace(dynamics="hull", condition_feature_mode="enhanced", condition_surface_eps=1e-6)
        pos = torch.tensor(
            [[[0.0, 0.10, 0.0, 0.0, 1.0, 0.0, 0.0],
              [0.5, 0.30, 0.0, 0.2, 0.0, 1.0, 0.0]]],
            dtype=torch.float,
        )
        cond = torch.randn(1, 1, 1)
        prompt = torch.tensor(
            [[[1.0, 0.0, 0.0, 0.3],
              [1.0, 0.0, 0.0, 0.3]]],
            dtype=torch.float,
        )
        packed = pack_condition_features({"pos": pos, "cond": cond, "prompt": prompt}, args)
        self.assertEqual(packed.shape[-1], 4 + 3 + 1 + 1 + BC_TYPE_DIM + 1 + 7)
        enhanced = packed[:, :, -7:]
        wall_mask = enhanced[:, :, 1:2]
        self.assertAlmostEqual(wall_mask[0, 0, 0].item(), 1.0, places=6)
        self.assertAlmostEqual(wall_mask[0, 1, 0].item(), 0.0, places=6)

    def test_craft_basic_features_use_normals_and_case_cond(self):
        args = types.SimpleNamespace(dynamics="craft", condition_feature_mode="basic")
        pos = torch.randn(1, 5, 7)
        cond = torch.randn(1, 1, 3)
        prompt = torch.randn(1, 5, 4)
        packed = pack_condition_features({"pos": pos, "cond": cond, "prompt": prompt}, args)
        self.assertEqual(tuple(packed.shape), (1, 5, 4 + 3 + 1 + 1 + BC_TYPE_DIM + 3))
        self.assertTrue(torch.allclose(packed[:, :, 4:7], pos[:, :, 4:7]))

    def test_crash_basic_features_use_normals_and_single_case_cond(self):
        args = types.SimpleNamespace(dynamics="crash", condition_feature_mode="basic")
        pos = torch.randn(1, 6, 7)
        cond = torch.randn(1, 1, 1)
        prompt = torch.randn(1, 6, 4)
        packed = pack_condition_features({"pos": pos, "cond": cond, "prompt": prompt}, args)
        self.assertEqual(tuple(packed.shape), (1, 6, 4 + 3 + 1 + 1 + BC_TYPE_DIM + 1))
        self.assertTrue(torch.allclose(packed[:, :, 4:7], pos[:, :, 4:7]))

    def test_crash_compact_features_drop_zero_placeholders(self):
        args = types.SimpleNamespace(dynamics="crash", condition_feature_mode="compact")
        pos = torch.randn(1, 6, 7)
        cond = torch.randn(1, 1, 1)
        prompt = torch.randn(1, 6, 4)
        packed = pack_condition_features({"pos": pos, "cond": cond, "prompt": prompt}, args)
        self.assertEqual(tuple(packed.shape), (1, 6, 4 + 3 + 1))
        self.assertTrue(torch.allclose(packed[:, :, 4:7], pos[:, :, 4:7]))

    def test_crash_enhanced_features_expand_dim_and_are_not_all_zero(self):
        args = types.SimpleNamespace(dynamics="crash", condition_feature_mode="enhanced")
        pos = torch.randn(1, 6, 7)
        cond = torch.randn(1, 1, 1)
        prompt = torch.randn(1, 6, 4)
        packed = pack_condition_features({"pos": pos, "cond": cond, "prompt": prompt}, args)
        self.assertEqual(packed.shape[-1], 4 + 3 + 1 + 1 + BC_TYPE_DIM + 1 + 8)
        enhanced = packed[:, :, -8:]
        self.assertGreater(torch.abs(enhanced).sum().item(), 0.0)

    def test_crash_compact_enhanced_features_match_expected_dim(self):
        args = types.SimpleNamespace(dynamics="crash", condition_feature_mode="compact_enhanced")
        pos = torch.randn(1, 6, 7)
        cond = torch.randn(1, 1, 1)
        prompt = torch.randn(1, 6, 4)
        packed = pack_condition_features({"pos": pos, "cond": cond, "prompt": prompt}, args)
        self.assertEqual(packed.shape[-1], 4 + 3 + 1 + 8)

    def test_zero_init_adapter_is_identity(self):
        adapter = ZeroInitConditionAdapter(cond_dim=6, hidden_dim=8, model_dim=10)
        h = torch.randn(2, 5, 10)
        cond = torch.randn(2, 5, 6)
        out = adapter(h, cond)
        self.assertTrue(torch.allclose(out, h))

    def test_zero_init_kan_adapter_is_identity(self):
        adapter = ZeroInitConditionAdapter(
            cond_dim=6,
            hidden_dim=8,
            model_dim=10,
            mode="kan",
            kan_grid_size=8,
            kan_grid_min=-2.0,
            kan_grid_max=2.0,
            kan_use_base=True,
        )
        h = torch.randn(2, 5, 10)
        cond = torch.randn(2, 5, 6)
        out = adapter(h, cond)
        self.assertTrue(torch.allclose(out, h))

    def test_zero_init_spline_kan_adapter_is_identity(self):
        adapter = ZeroInitConditionAdapter(
            cond_dim=6,
            hidden_dim=8,
            model_dim=10,
            mode="spline_kan",
            kan_grid_size=8,
            kan_grid_min=-2.0,
            kan_grid_max=2.0,
            kan_use_base=True,
            kan_spline_order=3,
        )
        h = torch.randn(2, 5, 10)
        cond = torch.randn(2, 5, 6)
        out = adapter(h, cond)
        self.assertTrue(torch.allclose(out, h))

    def test_hierarchical_feature_groups_have_expected_shapes(self):
        args = types.SimpleNamespace(dynamics="hull")
        pos = torch.randn(1, 5, 7)
        cond = torch.randn(1, 1, 1)
        prompt = torch.randn(1, 5, 4)
        groups = pack_condition_feature_groups({"pos": pos, "cond": cond, "prompt": prompt}, args)
        self.assertEqual(tuple(groups["local"].shape), (1, 5, 12))
        self.assertEqual(tuple(groups["prompt"].shape), (1, 5, 4))
        self.assertEqual(tuple(groups["global"].shape), (1, 5, 1))

    def test_hierarchical_role_combination_and_dims(self):
        args = types.SimpleNamespace(dynamics="nasa")
        pos = torch.randn(1, 6, 3)
        cond = torch.randn(1, 1, 2)
        prompt = torch.randn(1, 6, 4)
        groups = pack_condition_feature_groups({"pos": pos, "cond": cond, "prompt": prompt}, args)
        layer_roles = resolve_hierarchical_adapter_roles([0, 2, 4, 6], "")
        self.assertEqual(layer_roles, {0: "local_prompt", 2: "prompt", 4: "prompt", 6: "prompt_global"})
        layer_dims = get_hierarchical_condition_dims(groups, layer_roles)
        self.assertEqual(layer_dims[0], 12 + 4)
        self.assertEqual(layer_dims[2], 4)
        self.assertEqual(layer_dims[6], 4 + 2)
        prompt_global = combine_condition_feature_groups(groups, "prompt_global")
        self.assertEqual(tuple(prompt_global.shape), (1, 6, 6))

    def test_wrapper_forward_shape_matches_backbone(self):
        backbone = DummyBackbone(input_dim=10, hidden_dim=16, out_dim=3, n_blocks=4)
        wrapper = GeoPTWithConditionAdapter(backbone, inject_layers=[0, 1], cond_dim=6, hidden_dim=8)
        x = torch.randn(2, 5, 3)
        fx = torch.randn(2, 5, 7)
        cond = torch.randn(2, 5, 6)
        base = backbone(x, fx)
        wrapped, stats = wrapper.forward_with_cond(x, fx, cond, return_adapter_stats=True)
        self.assertEqual(tuple(base.shape), tuple(wrapped.shape))
        self.assertTrue(torch.allclose(base, wrapped))
        self.assertTrue("adapter_reg" in stats)

    def test_wrapper_forward_shape_matches_backbone_with_kan_adapter(self):
        backbone = DummyBackbone(input_dim=10, hidden_dim=16, out_dim=3, n_blocks=4)
        wrapper = GeoPTWithConditionAdapter(
            backbone,
            inject_layers=[0, 1],
            cond_dim=6,
            hidden_dim=8,
            adapter_mode="kan",
            adapter_kwargs={
                "kan_grid_size": 8,
                "kan_grid_min": -2.0,
                "kan_grid_max": 2.0,
                "kan_use_base": True,
            },
        )
        x = torch.randn(2, 5, 3)
        fx = torch.randn(2, 5, 7)
        cond = torch.randn(2, 5, 6)
        base = backbone(x, fx)
        wrapped, stats = wrapper.forward_with_cond(x, fx, cond, return_adapter_stats=True)
        self.assertEqual(tuple(base.shape), tuple(wrapped.shape))
        self.assertTrue(torch.allclose(base, wrapped))
        self.assertTrue("adapter_reg" in stats)

    def test_wrapper_forward_shape_matches_backbone_with_spline_kan_adapter(self):
        backbone = DummyBackbone(input_dim=10, hidden_dim=16, out_dim=3, n_blocks=4)
        wrapper = GeoPTWithConditionAdapter(
            backbone,
            inject_layers=[0, 1],
            cond_dim=6,
            hidden_dim=8,
            adapter_mode="spline_kan",
            adapter_kwargs={
                "kan_grid_size": 8,
                "kan_grid_min": -2.0,
                "kan_grid_max": 2.0,
                "kan_use_base": True,
                "kan_spline_order": 3,
            },
        )
        x = torch.randn(2, 5, 3)
        fx = torch.randn(2, 5, 7)
        cond = torch.randn(2, 5, 6)
        base = backbone(x, fx)
        wrapped, stats = wrapper.forward_with_cond(x, fx, cond, return_adapter_stats=True)
        self.assertEqual(tuple(base.shape), tuple(wrapped.shape))
        self.assertTrue(torch.allclose(base, wrapped))
        self.assertTrue("adapter_reg" in stats)

    def test_wrapper_returns_penultimate_hidden(self):
        backbone = DummyBackbone(input_dim=10, hidden_dim=16, out_dim=3, n_blocks=4)
        wrapper = GeoPTWithConditionAdapter(backbone, inject_layers=[0, 1], cond_dim=6, hidden_dim=8)
        x = torch.randn(2, 5, 3)
        fx = torch.randn(2, 5, 7)
        cond = torch.randn(2, 5, 6)
        out, penultimate, stats = wrapper.forward_with_cond_features(
            x,
            fx,
            cond,
            return_adapter_stats=True,
        )
        self.assertEqual(tuple(out.shape), (2, 5, 3))
        self.assertEqual(tuple(penultimate.shape), (2, 5, 16))
        self.assertTrue("adapter_reg" in stats)

    def test_wrapper_without_valid_layers_matches_backbone(self):
        backbone = DummyBackbone(input_dim=10, hidden_dim=16, out_dim=3, n_blocks=4)
        wrapper = GeoPTWithConditionAdapter(backbone, inject_layers=[8, 12], cond_dim=6, hidden_dim=8)
        x = torch.randn(2, 5, 3)
        fx = torch.randn(2, 5, 7)
        cond = torch.randn(2, 5, 6)
        base = backbone(x, fx)
        wrapped, _ = wrapper.forward_with_cond(x, fx, cond, return_adapter_stats=True)
        self.assertEqual(wrapper.inject_layers, [])
        self.assertTrue(torch.allclose(base, wrapped))

    def test_hierarchical_wrapper_accepts_per_role_condition_tensors(self):
        backbone = DummyBackbone(input_dim=10, hidden_dim=16, out_dim=3, n_blocks=5)
        wrapper = GeoPTWithConditionAdapter(
            backbone,
            inject_layers=[0, 2, 3],
            cond_dim=None,
            hidden_dim=8,
            layer_cond_dims={0: 6, 2: 4, 3: 7},
            layer_roles={0: "local_prompt", 2: "prompt", 3: "prompt_global"},
        )
        x = torch.randn(2, 5, 3)
        fx = torch.randn(2, 5, 7)
        cond = {
            "local_prompt": torch.randn(2, 5, 6),
            "prompt": torch.randn(2, 5, 4),
            "prompt_global": torch.randn(2, 5, 7),
        }
        base = backbone(x, fx)
        wrapped, stats = wrapper.forward_with_cond(x, fx, cond, return_adapter_stats=True)
        self.assertEqual(tuple(base.shape), tuple(wrapped.shape))
        self.assertTrue(torch.allclose(base, wrapped))
        self.assertTrue("adapter_reg" in stats)

    def test_freeze_unfreeze_changes_expected_blocks(self):
        backbone = DummyBackbone(input_dim=10, hidden_dim=16, out_dim=3, n_blocks=4)
        wrapper = GeoPTWithConditionAdapter(backbone, inject_layers=[0, 1], cond_dim=6, hidden_dim=8)

        wrapper.freeze_backbone(train_head=True)
        self.assertEqual(wrapper.trainable_block_indices(), [3])
        self.assertTrue(all(param.requires_grad for param in wrapper.adapters.parameters()))

        wrapper.unfreeze_last_k_blocks(2, train_head=True)
        self.assertEqual(wrapper.trainable_block_indices(), [2, 3])

        wrapper.unfreeze_all_backbone()
        self.assertEqual(wrapper.trainable_block_indices(), [0, 1, 2, 3])

    def test_feature_dim_helper_matches_packed_tensor(self):
        args = types.SimpleNamespace(dynamics="hull", condition_feature_mode="basic")
        pos = torch.randn(1, 5, 7)
        cond = torch.randn(1, 1, 1)
        prompt = torch.randn(1, 5, 4)
        packed = pack_condition_features({"pos": pos, "cond": cond, "prompt": prompt}, args)
        inferred = get_condition_feature_dim(pos, cond, args)
        self.assertEqual(inferred, packed.shape[-1])

    def test_enhanced_feature_dim_helper_matches_packed_tensor(self):
        args = types.SimpleNamespace(dynamics="nasa", condition_feature_mode="enhanced")
        pos = torch.randn(1, 5, 3)
        cond = torch.randn(1, 1, 2)
        prompt = torch.randn(1, 5, 4)
        packed = pack_condition_features({"pos": pos, "cond": cond, "prompt": prompt}, args)
        inferred = get_condition_feature_dim(pos, cond, args)
        self.assertEqual(inferred, packed.shape[-1])


if __name__ == "__main__":
    unittest.main()

import os
import numpy as np
import torch
import torch.nn as nn
from typing import Dict

from layers.crash_aligned_prompt import CrashAlignedPrompt
from layers.drivaer_pressure_adapter import PressureSafeDrivAerAdapter
from layers.patch_spectral_adapter import PatchSpectralAdapter
from layers.random_fourier_spectral import RandomFourierSpectralBranch
from exp.dynamics_config import get_prompt_builder
from exp.exp_basic import Exp_Basic, count_parameters
from utils.condition_consistency import ConditionConsistencyRegularizer
from utils.crash_enhancements import CrashAngleBucketHead, CrashAuxiliaryRegularizer
from utils.condition_frame import (
    build_background_field,
    build_condition_frame,
    inverse_rotate_output,
    rotate_prompt,
    transform_position_features,
)
from layers.local_dynamics_nonlocal import LocalDynamicsNonLocal
from layers.learnable_dynamics_prompt import (
    build_learnable_dynamics_prompt,
    compute_direction_aux_loss,
    default_direction_aux_weight,
    ensure_module_finite,
    ZeroInitLearnablePromptFusion,
)
from layers.output_residual_head import ZeroInitOutputResidualHead
from layers.parity_head import ZeroInitParityHead, extract_signed_condition
from layers.prompt_calibrator import ZeroInitPromptCalibrator
from models.geopt_adapter_wrapper import GeoPTWithConditionAdapter
from layers.condition_adapter import ensure_module_finite as ensure_condition_adapter_finite
from utils.aircraft_full_physics import (
    AirCraftFullPhysicsLoss,
    build_aircraft_full_state,
    project_aircraft_observation,
)
from utils.crash_full_physics import (
    CrashFullPhysicsLoss,
    build_crash_full_state,
    project_crash_observation,
)
from utils.full_physics_common import build_surface_band_points, parse_float_list
from utils.feature_pack import (
    combine_condition_feature_groups,
    get_condition_feature_dim,
    get_hierarchical_condition_dims,
    pack_condition_feature_groups,
    pack_condition_features,
    repeat_case_cond_to_points,
    resolve_hierarchical_adapter_roles,
)
from utils.hodge_projector import HodgeProjector
from utils.loss import L2Loss
from utils.light_physics import (
    CrashLightPhysicsRegularizer,
    EMADynamicWeightAverager,
    FluidLightPhysicsRegularizer,
    SurfaceLightPhysicsRegularizer,
)
from utils.nasa_full_physics import (
    NASAFullPhysicsLoss,
    build_nasa_full_state,
    project_nasa_observation,
)
from utils.prompt_residual import PromptResidualAdapter
from utils.retrieval_index import load_or_build_retrieval_index
from utils.retrieval_prior import apply_retrieval_prior, compute_retrieval_neighbors
from utils.visual import visual
from utils.dtchull_full_physics import (
    DTCHullFullPhysicsLoss,
    build_dtchull_full_state,
    project_dtchull_observation,
)
from utils.dtchull_physics import DTCHullPhysicsRegularizer
from utils.weak_form import WeakFormRegularizer


class Exp_Steady(Exp_Basic):
    def __init__(self, args):
        super(Exp_Steady, self).__init__(args)

        if not hasattr(self.args, "dynamics"):
            raise ValueError("args.dynamics is required.")

        self._condition_adapter_routing = getattr(self.args, "adapter_conditioning", "flat")
        self._hierarchical_layer_roles = {}
        self.use_retrieval_prior = bool(getattr(self.args, "use_retrieval_prior", 0))
        self.use_retrieval_adapter = bool(getattr(self.args, "use_retrieval_adapter", 0))
        self.retrieval_index = None
        self.prompt_builder = get_prompt_builder(self.args.dynamics, self.args)
        self.learnable_dynamics_prompt = self._build_learnable_dynamics_prompt()
        self.learnable_prompt_fusion = self._build_learnable_prompt_fusion()
        self.rff_spectral_branch = self._build_rff_spectral_branch()
        self.patch_spectral_adapter = self._build_patch_spectral_adapter()
        self.crash_aligned_prompt = self._build_crash_aligned_prompt()
        self.prompt_calibrator = self._build_prompt_calibrator()
        self.local_dynamics_nonlocal = self._build_local_dynamics_nonlocal()
        self.prompt_adapter = self._build_prompt_adapter()
        self.condition_adapter = self._build_condition_adapter()
        self.output_residual_head = self._build_output_residual_head()
        self.intermediate_base_head = self._build_intermediate_base_head()
        self.drivaer_pressure_adapter = self._build_drivaer_pressure_adapter()
        self.crash_angle_head = self._build_crash_angle_head()
        self.parity_head = self._build_parity_head()
        self.crash_aux_regularizer = self._build_crash_aux_regularizer()
        self._adapter_stage = None
        self._crash_aligned_stage = None
        self._rff_spectral_stage = None
        self._patch_spectral_stage = None
        self.condition_consistency = self._build_condition_consistency()
        self.hodge_projector = self._build_hodge_projector()
        self.weak_form = self._build_weak_form()
        self.dtchull_physics = self._build_dtchull_physics()
        self.light_physics = self._build_light_physics()
        self.light_physics_dwa = self._build_light_physics_dwa()
        self.dtchull_full_physics = self._build_dtchull_full_physics()
        self.nasa_full_physics = self._build_nasa_full_physics()
        self.aircraft_full_physics = self._build_aircraft_full_physics()
        self.crash_full_physics = self._build_crash_full_physics()
        self._last_prompt_stats = {}
        self._last_prompt_components = {}
        self._cached_frame_rotation = None
        self._cached_spectral_deltas = None
        self._cached_spectral_output_delta = None
        self._cached_patch_spectral_z = None
        self._cached_patch_spectral_prompt = None
        self._cached_patch_spectral_stats = {}
        self._cached_intermediate_hidden = None
        self._ema_state = None
        print(f"[Exp_Steady] dynamics_config={self.args.dynamics} loaded.")

    def _tensor_debug_summary(self, name, value):
        if value is None:
            return f"{name}: None"
        if isinstance(value, dict):
            parts = [self._tensor_debug_summary(f"{name}.{k}", v) for k, v in value.items()]
            return "\n".join(parts)
        if not torch.is_tensor(value):
            return f"{name}: type={type(value).__name__}"
        with torch.no_grad():
            shape = tuple(value.shape)
            dtype = str(value.dtype)
            device = str(value.device)
            total = int(value.numel())
            finite_mask = torch.isfinite(value)
            finite = int(finite_mask.sum().item())
            nan_count = int(torch.isnan(value).sum().item()) if value.is_floating_point() else 0
            inf_count = int(torch.isinf(value).sum().item()) if value.is_floating_point() else 0
            if finite > 0:
                finite_vals = value[finite_mask]
                min_val = float(finite_vals.min().item())
                max_val = float(finite_vals.max().item())
                mean_val = float(finite_vals.mean().item())
            else:
                min_val = float("nan")
                max_val = float("nan")
                mean_val = float("nan")
        return (
            f"{name}: shape={shape} dtype={dtype} device={device} "
            f"finite={finite}/{total} nan={nan_count} inf={inf_count} "
            f"min={min_val:.6e} max={max_val:.6e} mean={mean_val:.6e}"
        )

    def _raise_nonfinite(self, stage, **tensors):
        lines = [f"[NonFinite] stage={stage}"]
        for name, value in tensors.items():
            lines.append(self._tensor_debug_summary(name, value))
        message = "\n".join(lines)
        raise RuntimeError(message)

    def _ensure_finite(self, stage, **tensors):
        bad = {}
        for name, value in tensors.items():
            if value is None:
                continue
            if isinstance(value, dict):
                nested_bad = {
                    k: v for k, v in value.items()
                    if torch.is_tensor(v) and not torch.isfinite(v).all()
                }
                if nested_bad:
                    bad[name] = nested_bad
                continue
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                bad[name] = value
        if bad:
            self._raise_nonfinite(stage, **bad)

    def _reset_final_block_head(self, backbone):
        final_block = backbone.blocks[-1]
        ln3 = getattr(final_block, "ln_3", None)
        mlp2 = getattr(final_block, "mlp2", None)
        if ln3 is not None:
            nn.init.ones_(ln3.weight)
            nn.init.zeros_(ln3.bias)
        if mlp2 is not None:
            nn.init.xavier_uniform_(mlp2.weight)
            if mlp2.bias is not None:
                nn.init.zeros_(mlp2.bias)

    def _ensure_final_block_head_finite(self, backbone, stage):
        final_block = backbone.blocks[-1]
        bad = {}
        for name in ["ln_3.weight", "ln_3.bias", "mlp2.weight", "mlp2.bias"]:
            module_name, param_name = name.split(".")
            module = getattr(final_block, module_name, None)
            if module is None or not hasattr(module, param_name):
                continue
            param = getattr(module, param_name)
            if torch.is_tensor(param) and not torch.isfinite(param).all():
                bad[name] = param
        if bad:
            self._reset_final_block_head(backbone)
            post_bad = {}
            for name in ["ln_3.weight", "ln_3.bias", "mlp2.weight", "mlp2.bias"]:
                module_name, param_name = name.split(".")
                module = getattr(final_block, module_name, None)
                if module is None or not hasattr(module, param_name):
                    continue
                param = getattr(module, param_name)
                if torch.is_tensor(param) and not torch.isfinite(param).all():
                    post_bad[name] = param
            if post_bad:
                self._raise_nonfinite(f"{stage}.final_block_head_reset_failed", **post_bad)

    def _build_learnable_dynamics_prompt(self):
        if not getattr(self.args, "use_learnable_dynamics_prompt", 0):
            print("[LearnableDynamicsPrompt] disabled")
            return None
        if getattr(self.args, "prompt_mode", "manual") != "manual":
            raise ValueError("Learnable dynamics prompt expects prompt_mode=manual.")
        if getattr(self.args, "use_prompt_calibrator", 0):
            raise ValueError("Learnable dynamics prompt should not be combined with the generic prompt calibrator.")
        if getattr(self.args, "use_prompt_residual", 0):
            raise ValueError("Learnable dynamics prompt should not be combined with the prompt residual branch.")
        if getattr(self.args, "use_local_dynamics_nonlocal", 0):
            raise ValueError("Learnable dynamics prompt should not be combined with LocalDynamicsNonLocal.")

        point_dim = self.train_loader.dataset.tensors[0].shape[-1]
        cond_dim = self.train_loader.dataset.tensors[2].shape[-1]
        module = build_learnable_dynamics_prompt(
            dynamics=self.args.dynamics,
            point_dim=point_dim,
            cond_dim=cond_dim,
            hidden_dim=self.args.learnable_dynamics_hidden,
        )
        module = module.cuda()
        try:
            ensure_module_finite("learnable_prompt.after_cuda", module)
        except RuntimeError:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
            ensure_module_finite("learnable_prompt.after_cuda_reset", module)
        print(f"[LearnableDynamicsPrompt] enabled={True}")
        print(
            f"[LearnableDynamicsPrompt] hidden_dim={self.args.learnable_dynamics_hidden} "
            f"point_dim={point_dim} cond_dim={cond_dim}"
        )
        count_parameters(module)
        return module

    def _build_learnable_prompt_fusion(self):
        if not getattr(self.args, "use_learnable_prompt_fusion", 0):
            print("[LearnablePromptFusion] disabled")
            return None
        if self.learnable_dynamics_prompt is None:
            raise ValueError("Learnable prompt fusion requires use_learnable_dynamics_prompt=1.")
        point_dim = self.train_loader.dataset.tensors[0].shape[-1]
        cond_dim = self.train_loader.dataset.tensors[2].shape[-1]
        module = ZeroInitLearnablePromptFusion(
            point_dim=point_dim,
            cond_dim=cond_dim,
            hidden_dim=self.args.learnable_prompt_fusion_hidden,
            prompt_dim=4,
        )
        module = module.cuda()
        try:
            ensure_module_finite("learnable_prompt_fusion.after_cuda", module)
        except RuntimeError:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
            ensure_module_finite("learnable_prompt_fusion.after_cuda_reset", module)
        print(f"[LearnablePromptFusion] enabled={True}")
        print(
            f"[LearnablePromptFusion] hidden_dim={self.args.learnable_prompt_fusion_hidden} "
            f"point_dim={point_dim} cond_dim={cond_dim}"
        )
        count_parameters(module)
        return module

    def _build_rff_spectral_branch(self):
        if not getattr(self.args, "use_rff_spectral_branch", 0):
            print("[RFFSpectral] disabled")
            return None
        point_dim = self.train_loader.dataset.tensors[0].shape[-1]
        cond_dim = self.train_loader.dataset.tensors[2].shape[-1]
        module = RandomFourierSpectralBranch(
            point_dim=point_dim,
            cond_dim=cond_dim,
            hidden_dim=self.args.n_hidden,
            out_dim=self.args.out_dim,
            inject_layers=self.args.rff_spectral_layers,
            rff_dim=self.args.rff_spectral_dim,
            num_heads=self.args.rff_spectral_heads,
            slice_num=self.args.rff_spectral_slice_num,
            depth=self.args.rff_spectral_depth,
            dropout=self.args.dropout,
            scale=self.args.rff_spectral_scale,
            seed=self.args.rff_spectral_seed,
            output_mode=self.args.rff_spectral_output_mode,
        ).cuda()
        print(f"[RFFSpectral] enabled={True}")
        print(
            f"[RFFSpectral] rff_dim={self.args.rff_spectral_dim} depth={self.args.rff_spectral_depth} "
            f"inject_layers={self.args.rff_spectral_layers} output_mode={self.args.rff_spectral_output_mode}"
        )
        count_parameters(module)
        return module

    def _build_patch_spectral_adapter(self):
        if not getattr(self.args, "use_patch_spectral_adapter", 0):
            print("[PatchSpectral] disabled")
            return None
        module = PatchSpectralAdapter(
            dynamics=self.args.dynamics,
            hidden_dim=self.args.n_hidden,
            inject_layers=self.args.patch_spectral_layers,
            k=self.args.patch_spectral_k,
            q_dim=self.args.patch_spectral_q_dim,
            adapter_hidden_dim=self.args.patch_spectral_hidden,
            z_dim=self.args.patch_spectral_z_dim,
            knn_chunk_size=self.args.patch_spectral_knn_chunk,
            candidate_size=self.args.patch_spectral_candidate_size,
            surface_eps=self.args.patch_spectral_surface_eps,
            waterline=self.args.patch_spectral_waterline,
            nasa_stream_eta=self.args.patch_spectral_nasa_stream_eta,
            hull_stream_weight=self.args.patch_spectral_hull_stream_weight,
            hull_waterline_weight=self.args.patch_spectral_hull_waterline_weight,
            hull_perp_weight=self.args.patch_spectral_hull_perp_weight,
            crash_stream_weight=self.args.patch_spectral_crash_stream_weight,
            crash_perp_weight=self.args.patch_spectral_crash_perp_weight,
            topk_pool=self.args.patch_spectral_topk_pool,
            feature_mode=self.args.patch_spectral_feature_mode,
            transform_mode=self.args.patch_spectral_transform,
            low_freq_modes=self.args.patch_spectral_low_freq_modes,
            output_mode=self.args.patch_spectral_output_mode,
            output_dim=self.args.out_dim,
            spec_reg_weight=self.args.lambda_patch_spectral,
            use_gate=bool(self.args.patch_spectral_use_gate),
            gate_hidden_dim=self.args.patch_spectral_gate_hidden,
            gate_init=self.args.patch_spectral_gate_init,
            use_case_scale=bool(getattr(self.args, "patch_spectral_use_case_scale", 0)),
            case_scale_hidden_dim=getattr(self.args, "patch_spectral_case_scale_hidden", 32),
            use_hotspot_scale=bool(getattr(self.args, "patch_spectral_use_hotspot_scale", 0)),
            hotspot_scale_hidden_dim=getattr(self.args, "patch_spectral_hotspot_scale_hidden", 32),
            use_hotspot_mask=bool(getattr(self.args, "patch_spectral_use_hotspot_mask", 0)),
            hotspot_mask_hidden_dim=getattr(self.args, "patch_spectral_hotspot_mask_hidden", 32),
            hotspot_mask_init=getattr(self.args, "patch_spectral_hotspot_mask_init", 0.9),
            secondary_k=getattr(self.args, "patch_spectral_secondary_k", 0),
            crash_knn_normal_weight=getattr(self.args, "patch_spectral_crash_knn_normal_weight", 0.0),
            freq_mixer=self.args.patch_spectral_freq_mixer,
            freq_mixer_kernel=self.args.patch_spectral_freq_mixer_kernel,
            use_coeff_stats=bool(self.args.patch_spectral_use_coeff_stats),
        ).cuda()
        print(f"[PatchSpectral] enabled={True}")
        print(
            f"[PatchSpectral] k={self.args.patch_spectral_k} "
            f"layers={self.args.patch_spectral_layers} z_dim={self.args.patch_spectral_z_dim} "
            f"candidate_size={self.args.patch_spectral_candidate_size} "
            f"feature_mode={self.args.patch_spectral_feature_mode} "
            f"transform={self.args.patch_spectral_transform} "
            f"output_mode={self.args.patch_spectral_output_mode} "
            f"use_gate={self.args.patch_spectral_use_gate} "
            f"case_scale={getattr(self.args, 'patch_spectral_use_case_scale', 0)} "
            f"hotspot_scale={getattr(self.args, 'patch_spectral_use_hotspot_scale', 0)} "
            f"hotspot_mask={getattr(self.args, 'patch_spectral_use_hotspot_mask', 0)} "
            f"secondary_k={getattr(self.args, 'patch_spectral_secondary_k', 0)} "
            f"crash_knn_normal_weight={getattr(self.args, 'patch_spectral_crash_knn_normal_weight', 0.0)} "
            f"freq_mixer={self.args.patch_spectral_freq_mixer} "
            f"coeff_stats={self.args.patch_spectral_use_coeff_stats}"
        )
        count_parameters(module)
        return module

    def _build_crash_aligned_prompt(self):
        if not getattr(self.args, "use_crash_aligned_prompt", 0):
            print("[CrashAlignedPrompt] disabled")
            return None
        if self.args.dynamics != "crash":
            raise ValueError("Crash aligned prompt is only supported for dynamics='crash'.")
        if getattr(self.args, "prompt_mode", "manual") != "manual":
            raise ValueError("Crash aligned prompt expects prompt_mode=manual.")
        if getattr(self.args, "use_condition_frame", 0):
            raise ValueError("Crash aligned prompt should not be combined with the generic condition-aligned frame.")
        if getattr(self.args, "use_prompt_calibrator", 0):
            raise ValueError("Crash aligned prompt should not be combined with the generic prompt calibrator.")
        if getattr(self.args, "use_prompt_residual", 0):
            raise ValueError("Crash aligned prompt should not be combined with the prompt residual branch.")
        if getattr(self.args, "use_local_dynamics_nonlocal", 0):
            raise ValueError("Crash aligned prompt should not be combined with LocalDynamicsNonLocal.")
        if self.use_retrieval_prior or self.use_retrieval_adapter:
            raise ValueError("Crash aligned prompt v1 does not support retrieval augmentation.")

        module = CrashAlignedPrompt(
            init_a=self.args.crash_align_init_a,
            init_alpha=self.args.crash_align_init_alpha,
            init_b=self.args.crash_align_init_b,
        ).cuda()
        print(f"[CrashAlignedPrompt] enabled={True}")
        print(
            f"[CrashAlignedPrompt] init_a={self.args.crash_align_init_a} "
            f"init_alpha={self.args.crash_align_init_alpha} "
            f"init_b={self.args.crash_align_init_b}"
        )
        print(f"[CrashAlignedPrompt] head_only_epochs={self.args.crash_align_head_only_epochs}")
        count_parameters(module)
        return module

    def _build_prompt_calibrator(self):
        if not getattr(self.args, "use_prompt_calibrator", 0):
            print("[PromptCalibrator] disabled")
            return None
        point_dim = self.train_loader.dataset.tensors[0].shape[-1]
        cond_dim = self.train_loader.dataset.tensors[2].shape[-1]
        calibrator = ZeroInitPromptCalibrator(
            point_dim=point_dim,
            cond_dim=cond_dim,
            hidden_dim=self.args.prompt_calibrator_hidden,
            max_log_scale=self.args.prompt_calibrator_max_log_scale,
        ).cuda()
        print(f"[PromptCalibrator] enabled={True}")
        print(
            f"[PromptCalibrator] hidden_dim={self.args.prompt_calibrator_hidden} "
            f"max_log_scale={self.args.prompt_calibrator_max_log_scale}"
        )
        count_parameters(calibrator)
        return calibrator

    def _build_local_dynamics_nonlocal(self):
        if not getattr(self.args, "use_local_dynamics_nonlocal", 0):
            print("[LocalDynamicsNonLocal] disabled")
            return None
        if getattr(self.args, "prompt_mode", "manual") != "manual":
            raise ValueError("LocalDynamicsNonLocal currently supports prompt_mode=manual only.")

        point_dim = self.train_loader.dataset.tensors[0].shape[-1]
        cond_dim = self.train_loader.dataset.tensors[2].shape[-1]
        module = LocalDynamicsNonLocal(
            point_dim=point_dim,
            cond_dim=cond_dim,
            prompt_dim=4,
            hidden_dim=self.args.local_dynamics_hidden,
            non_local_context=self.args.local_dynamics_nonlocal_context,
            non_local_reduction=self.args.local_dynamics_nonlocal_reduction,
            cond_scale=self.args.local_dynamics_cond_scale,
            act=self.args.act,
        ).cuda()
        print(f"[LocalDynamicsNonLocal] enabled={True}")
        print(f"[LocalDynamicsNonLocal] hidden_dim={self.args.local_dynamics_hidden}")
        print(f"[LocalDynamicsNonLocal] cond_dim={cond_dim}")
        print(
            f"[LocalDynamicsNonLocal] context={self.args.local_dynamics_nonlocal_context} "
            f"reduction={self.args.local_dynamics_nonlocal_reduction}"
        )
        count_parameters(module)
        return module

    def _build_prompt_adapter(self):
        if not getattr(self.args, "use_prompt_residual", 0):
            return None

        point_dim = self.train_loader.dataset.tensors[0].shape[-1]
        return PromptResidualAdapter(
            point_dim=point_dim,
            prompt_dim=4,
            hidden_dim=self.args.prompt_residual_hidden,
            scale=self.args.prompt_residual_scale,
        ).cuda()

    def _build_condition_adapter(self):
        if not getattr(self.args, "use_condition_adapter", 0):
            print("[ConditionAdapter] disabled")
            return None
        if self.args.dynamics not in {"nasa", "hull", "craft", "crash", "drivAerml"}:
            raise ValueError("Condition adapter currently supports NASA, DTCHull, AirCraft, Car-Crash, and DrivAerML.")
        if (
            getattr(self.args, "adapter_conditioning", "flat") == "hierarchical"
            and getattr(self.args, "condition_feature_mode", "basic") != "basic"
        ):
            raise ValueError("Hierarchical condition adapter v1 expects condition_feature_mode=basic.")

        pos_example = self.train_loader.dataset.tensors[0][:1]
        cond_example = self.train_loader.dataset.tensors[2][:1]
        routing = getattr(self.args, "adapter_conditioning", "flat")
        cond_dim = None
        layer_cond_dims = None
        layer_roles = None
        if routing == "hierarchical":
            prompt_example = torch.zeros(
                pos_example.shape[0],
                pos_example.shape[1],
                4,
                device=pos_example.device,
                dtype=pos_example.dtype,
            )
            feature_groups = pack_condition_feature_groups(
                {"pos": pos_example, "cond": cond_example, "prompt": prompt_example},
                self.args,
            )
            layer_roles = resolve_hierarchical_adapter_roles(
                self.args.adapter_layers,
                getattr(self.args, "hierarchical_adapter_roles", ""),
            )
            layer_cond_dims = get_hierarchical_condition_dims(feature_groups, layer_roles)
            self._hierarchical_layer_roles = layer_roles
        else:
            cond_dim = get_condition_feature_dim(pos_example, cond_example, self.args)
        wrapper = GeoPTWithConditionAdapter(
            backbone=self.model,
            inject_layers=self.args.adapter_layers,
            cond_dim=cond_dim,
            hidden_dim=self.args.adapter_hidden_dim,
            adapter_mode=self.args.adapter_mode,
            adapter_kwargs={
                "kan_grid_size": getattr(self.args, "adapter_kan_grid_size", 8),
                "kan_grid_min": getattr(self.args, "adapter_kan_grid_min", -2.0),
                "kan_grid_max": getattr(self.args, "adapter_kan_grid_max", 2.0),
                "kan_use_base": bool(getattr(self.args, "adapter_kan_use_base", 1)),
                "kan_spline_order": getattr(self.args, "adapter_kan_spline_order", 3),
            },
            layer_cond_dims=layer_cond_dims,
            layer_roles=layer_roles,
        )
        wrapper = wrapper.cuda()
        try:
            ensure_condition_adapter_finite("condition_adapter.after_cuda", wrapper.adapters)
        except RuntimeError:
            for adapter in wrapper.adapters.values():
                if hasattr(adapter, "reset_parameters"):
                    adapter.reset_parameters(zero_init=True)
            ensure_condition_adapter_finite("condition_adapter.after_cuda_reset", wrapper.adapters)
        print(f"[ConditionAdapter] enabled={True}")
        print(f"[ConditionAdapter] feature_mode={getattr(self.args, 'condition_feature_mode', 'basic')}")
        print(f"[ConditionAdapter] routing={routing}")
        if routing == "hierarchical":
            print(f"[ConditionAdapter] layer_roles={wrapper.layer_roles}")
            print(f"[ConditionAdapter] layer_cond_dims={wrapper.layer_cond_dims}")
        else:
            print(f"[ConditionAdapter] cond_dim={cond_dim}")
        print(f"[ConditionAdapter] inject_layers={wrapper.inject_layers}")
        print(f"[ConditionAdapter] mode={self.args.adapter_mode}")
        if self.args.adapter_mode in {"kan", "spline_kan"}:
            print(
                f"[ConditionAdapter] kan_grid_size={self.args.adapter_kan_grid_size} "
                f"kan_grid_range=({self.args.adapter_kan_grid_min}, {self.args.adapter_kan_grid_max}) "
                f"kan_use_base={bool(self.args.adapter_kan_use_base)} "
                f"kan_spline_order={getattr(self.args, 'adapter_kan_spline_order', 3)}"
            )
        if wrapper.ignored_layers:
            print(f"[ConditionAdapter] ignored_layers={wrapper.ignored_layers}")
        count_parameters(wrapper.adapters)
        return wrapper

    def _build_output_residual_head(self):
        if not getattr(self.args, "use_output_residual", 0):
            print("[OutputResidual] disabled")
            return None
        if self._use_any_strict_full_physics():
            raise ValueError("Zero-init output residual head is not supported together with strict full-physics modes.")

        point_dim = self.train_loader.dataset.tensors[0].shape[-1]
        case_dim = self.train_loader.dataset.tensors[2].shape[-1]
        head = ZeroInitOutputResidualHead(
            hidden_dim=self.args.n_hidden,
            point_dim=point_dim,
            prompt_dim=4,
            case_dim=case_dim,
            out_dim=self.args.out_dim,
            residual_hidden_dim=self.args.output_residual_hidden,
        ).cuda()
        print(f"[OutputResidual] enabled={True}")
        print(f"[OutputResidual] hidden_dim={self.args.output_residual_hidden}")
        count_parameters(head)
        return head

    def _build_intermediate_base_head(self):
        if not getattr(self.args, "use_intermediate_base_head", 0):
            print("[IntermediateBase] disabled")
            return None
        if self._use_any_strict_full_physics():
            raise ValueError("Intermediate base head is not supported together with strict full-physics modes.")
        if self.condition_adapter is not None:
            raise ValueError("Intermediate base head currently does not support condition_adapter.")

        layer_idx = int(getattr(self.args, "intermediate_base_layer", 4))
        if layer_idx < 0 or layer_idx >= int(self.args.n_layers) - 1:
            raise ValueError(
                f"intermediate_base_layer must be in [0, {int(self.args.n_layers) - 2}] for n_layers={self.args.n_layers}."
            )

        mode = str(getattr(self.args, "intermediate_base_mode", "additive"))
        target = str(getattr(self.args, "intermediate_base_target", "label"))
        if mode not in {"additive", "auxiliary", "residual", "gated_residual"}:
            raise ValueError(f"Unsupported intermediate_base_mode: {mode}.")
        if target not in {"label", "knn_smooth"}:
            raise ValueError(f"Unsupported intermediate_base_target: {target}.")
        if target == "knn_smooth" and self.patch_spectral_adapter is None:
            raise ValueError("intermediate_base_target='knn_smooth' requires the patch spectral adapter.")

        extra_layers = []
        extra_layers_text = str(getattr(self.args, "intermediate_base_extra_layers", "")).strip()
        if extra_layers_text:
            extra_layers = [int(value.strip()) for value in extra_layers_text.split(",") if value.strip()]
        if any(idx < 0 or idx >= int(self.args.n_layers) - 1 for idx in extra_layers):
            raise ValueError(
                f"intermediate_base_extra_layers must be in [0, {int(self.args.n_layers) - 2}]."
            )
        if layer_idx in extra_layers or len(set(extra_layers)) != len(extra_layers):
            raise ValueError("intermediate_base_extra_layers must be unique and exclude intermediate_base_layer.")
        extra_target = str(getattr(self.args, "intermediate_base_extra_target", "label"))
        if extra_target not in {"label", "knn_smooth"}:
            raise ValueError(f"Unsupported intermediate_base_extra_target: {extra_target}.")
        if extra_target == "knn_smooth" and self.patch_spectral_adapter is None:
            raise ValueError("A KNN-smoothed extra auxiliary target requires the patch spectral adapter.")

        point_dim = self.train_loader.dataset.tensors[0].shape[-1]
        case_dim = self.train_loader.dataset.tensors[2].shape[-1]
        head = ZeroInitOutputResidualHead(
            hidden_dim=self.args.n_hidden,
            point_dim=point_dim,
            prompt_dim=4,
            case_dim=case_dim,
            out_dim=self.args.out_dim,
            residual_hidden_dim=self.args.intermediate_base_hidden,
            zero_init=bool(getattr(self.args, "intermediate_base_zero_init", 0)),
        ).cuda()
        if mode == "gated_residual":
            head.residual_gate = ZeroInitOutputResidualHead(
                hidden_dim=self.args.n_hidden,
                point_dim=point_dim,
                prompt_dim=4,
                case_dim=case_dim,
                out_dim=self.args.out_dim,
                residual_hidden_dim=self.args.intermediate_base_hidden,
                zero_init=True,
            ).cuda()
        head.extra_heads = nn.ModuleDict(
            {
                str(idx): ZeroInitOutputResidualHead(
                    hidden_dim=self.args.n_hidden,
                    point_dim=point_dim,
                    prompt_dim=4,
                    case_dim=case_dim,
                    out_dim=self.args.out_dim,
                    residual_hidden_dim=self.args.intermediate_base_hidden,
                    zero_init=False,
                )
                for idx in extra_layers
            }
        ).cuda()
        if bool(getattr(self.args, "use_intermediate_hotspot_aux", 0)):
            if self.patch_spectral_adapter is None:
                raise ValueError("The hotspot auxiliary head requires the patch spectral adapter.")
            head.hotspot_head = ZeroInitOutputResidualHead(
                hidden_dim=self.args.n_hidden,
                point_dim=point_dim,
                prompt_dim=4,
                case_dim=case_dim,
                out_dim=self.args.out_dim,
                residual_hidden_dim=self.args.intermediate_base_hidden,
                zero_init=False,
            ).cuda()
        print(f"[IntermediateBase] enabled={True}")
        print(
            f"[IntermediateBase] layer={layer_idx} hidden_dim={self.args.intermediate_base_hidden} "
            f"mode={mode} target={target} zero_init={getattr(self.args, 'intermediate_base_zero_init', 0)} "
            f"detach={getattr(self.args, 'intermediate_base_detach', 1)} "
            f"base_lambda={getattr(self.args, 'lambda_intermediate_base', 0.0)} "
            f"residual_lambda={getattr(self.args, 'lambda_intermediate_residual', 0.0)} "
            f"extra_layers={extra_layers} extra_target={extra_target} "
            f"extra_weight={getattr(self.args, 'intermediate_base_extra_weight', 0.0)} "
            f"hotspot={getattr(self.args, 'use_intermediate_hotspot_aux', 0)} "
            f"hotspot_lambda={getattr(self.args, 'lambda_intermediate_hotspot', 0.0)} "
            f"schedule={getattr(self.args, 'intermediate_base_schedule', 'constant')}"
        )
        count_parameters(head)
        return head

    def _intermediate_aux_factor(self, epoch: int) -> float:
        schedule = str(getattr(self.args, "intermediate_base_schedule", "constant"))
        if schedule == "constant":
            return 1.0
        if schedule != "cosine_decay":
            raise ValueError(f"Unsupported intermediate_base_schedule: {schedule}.")
        start = max(0, int(getattr(self.args, "intermediate_base_decay_start", 150)))
        final_epoch = max(0, int(self.args.epochs) - 1)
        if epoch <= start or final_epoch <= start:
            return 1.0
        progress = min(1.0, float(epoch - start) / float(final_epoch - start))
        return 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    def _crash_frequency_output_loss(self, out, y):
        if self.patch_spectral_adapter is None:
            raise RuntimeError("Crash frequency output loss requires the patch spectral adapter.")
        max_centers = max(1, int(getattr(self.args, "crash_frequency_loss_centers", 4096)))
        out_patches = self.patch_spectral_adapter.point_value_patches(out, max_centers=max_centers)
        y_patches = self.patch_spectral_adapter.point_value_patches(y, max_centers=max_centers)
        transform = self.patch_spectral_adapter.haar.to(device=out.device, dtype=out.dtype)
        coeff_out = torch.einsum("kn,bmnc->bmkc", transform, out_patches)
        coeff_y = torch.einsum("kn,bmnc->bmkc", transform, y_patches)
        modes = coeff_out.shape[2]
        low_end = max(1, modes // 4)
        mid_end = max(low_end + 1, modes // 2)
        frequency_weights = coeff_out.new_full((modes,), 1.5)
        frequency_weights[:low_end] = 0.5
        frequency_weights[low_end:mid_end] = 1.0
        frequency_weights = frequency_weights / frequency_weights.mean()
        weighted_error = (
            (coeff_out - coeff_y).pow(2) * frequency_weights.view(1, 1, -1, 1)
        ).mean().sqrt()
        target_scale = coeff_y.pow(2).mean().sqrt().clamp_min(1e-6)
        return weighted_error / target_scale

    def _ema_prediction_modules(self):
        return {
            name: module
            for name, module in {
                "model": self.model,
                "learnable_dynamics_prompt": self.learnable_dynamics_prompt,
                "learnable_prompt_fusion": self.learnable_prompt_fusion,
                "rff_spectral_branch": self.rff_spectral_branch,
                "patch_spectral_adapter": self.patch_spectral_adapter,
                "crash_aligned_prompt": self.crash_aligned_prompt,
                "local_dynamics_nonlocal": self.local_dynamics_nonlocal,
                "prompt_calibrator": self.prompt_calibrator,
                "prompt_adapter": self.prompt_adapter,
                "condition_adapter": self.condition_adapter,
                "output_residual_head": self.output_residual_head,
                "drivaer_pressure_adapter": self.drivaer_pressure_adapter,
                "crash_angle_head": self.crash_angle_head,
                "parity_head": self.parity_head,
            }.items()
            if module is not None
        }

    def _update_ema(self):
        decay = float(getattr(self.args, "ema_decay", 0.999))
        if not 0.0 <= decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1).")
        named_parameters = {
            f"{module_name}.{param_name}": param
            for module_name, module in self._ema_prediction_modules().items()
            for param_name, param in module.named_parameters()
        }
        if self._ema_state is None:
            self._ema_state = {
                name: param.detach().clone()
                for name, param in named_parameters.items()
            }
            print(f"[EMA] initialized with {len(self._ema_state)} parameter tensors")
            return
        with torch.no_grad():
            for name, param in named_parameters.items():
                self._ema_state[name].mul_(decay).add_(param.detach(), alpha=1.0 - decay)

    def _apply_ema(self):
        if self._ema_state is None:
            raise RuntimeError("EMA was requested but no averaged parameters were collected.")
        with torch.no_grad():
            for module_name, module in self._ema_prediction_modules().items():
                for param_name, param in module.named_parameters():
                    param.copy_(self._ema_state[f"{module_name}.{param_name}"])
        print("[EMA] applied averaged prediction parameters before final checkpoint save")

    def _build_drivaer_pressure_adapter(self):
        if not getattr(self.args, "use_drivaer_pressure_adapter", 0):
            print("[DrivAerPressureAdapter] disabled")
            return None
        if self.args.dynamics != "drivAerml":
            raise ValueError("DrivAer pressure adapter is only supported for dynamics='drivAerml'.")
        if self.args.out_dim < 4:
            raise ValueError("DrivAer pressure adapter expects out_dim >= 4 for [p,u,v,w].")

        module = PressureSafeDrivAerAdapter(
            hidden_dim=self.args.n_hidden,
            adapter_hidden_dim=self.args.drivaer_pressure_adapter_hidden,
            case_token_dim=self.args.drivaer_pressure_adapter_case_dim,
            use_case_token=bool(self.args.drivaer_pressure_adapter_use_case_token),
            use_residual=bool(self.args.drivaer_pressure_adapter_use_residual),
            use_velocity=bool(self.args.drivaer_pressure_adapter_use_velocity),
            head_mode=self.args.drivaer_pressure_adapter_head_mode,
            detach_baseline=bool(self.args.drivaer_pressure_adapter_detach_baseline),
            surface_eps=self.args.drivaer_split_surface_eps,
            wake_x_norm_threshold=self.args.drivaer_wake_x_norm_threshold,
            near_sdf_threshold=self.args.drivaer_pressure_adapter_near_sdf_threshold,
            sdf_scale=self.args.drivaer_pressure_adapter_sdf_scale,
            sdf95=self.args.drivaer_pressure_adapter_sdf95,
            pressure_scale=self.args.drivaer_pressure_adapter_pressure_scale,
            residual_scale=self.args.drivaer_pressure_adapter_residual_scale,
            velocity_scale=self.args.drivaer_pressure_adapter_velocity_scale,
            scale_max=self.args.drivaer_pressure_adapter_scale_max,
            bias_scale=self.args.drivaer_pressure_adapter_bias_scale,
            surface_gamma_max=self.args.drivaer_pressure_adapter_surface_gamma_max,
            volume_gamma_max=self.args.drivaer_pressure_adapter_volume_gamma_max,
            velocity_gamma_max=self.args.drivaer_pressure_adapter_velocity_gamma_max,
            local_stat_mode=self.args.drivaer_pressure_adapter_local_stat_mode,
            local_stat_k=self.args.drivaer_pressure_adapter_local_stat_k,
            local_stat_candidate_size=self.args.drivaer_pressure_adapter_local_stat_candidate_size,
            local_stat_chunk_size=self.args.drivaer_pressure_adapter_local_stat_chunk,
        ).cuda()
        print("[DrivAerPressureAdapter] enabled=True")
        print(
            f"[DrivAerPressureAdapter] case_token={bool(self.args.drivaer_pressure_adapter_use_case_token)} "
            f"residual={bool(self.args.drivaer_pressure_adapter_use_residual)} "
            f"velocity={bool(self.args.drivaer_pressure_adapter_use_velocity)} "
            f"head_mode={self.args.drivaer_pressure_adapter_head_mode} "
            f"detach_baseline={bool(self.args.drivaer_pressure_adapter_detach_baseline)} "
            f"local_stat={self.args.drivaer_pressure_adapter_local_stat_mode}"
        )
        print(
            f"[DrivAerPressureAdapter] scale_max={self.args.drivaer_pressure_adapter_scale_max} "
            f"bias_scale={self.args.drivaer_pressure_adapter_bias_scale} "
            f"surface_gamma={self.args.drivaer_pressure_adapter_surface_gamma_max} "
            f"volume_gamma={self.args.drivaer_pressure_adapter_volume_gamma_max}"
        )
        count_parameters(module)
        return module

    def _build_crash_angle_head(self):
        if not getattr(self.args, "use_crash_angle_head", 0):
            print("[CrashAngleHead] disabled")
            return None
        if self.args.dynamics != "crash":
            raise ValueError("Crash angle head is only supported for dynamics='crash'.")
        if getattr(self.args, "use_crash_full_physics", 0):
            raise ValueError("Crash angle head is not supported together with Crash full-physics mode.")
        head = CrashAngleBucketHead(
            hidden_dim=self.args.n_hidden,
            out_dim=self.args.out_dim,
            bucket_deg=self.args.crash_angle_bucket_deg,
            bucket_embed_dim=self.args.crash_angle_bucket_embed_dim,
            head_hidden_dim=self.args.crash_angle_head_hidden,
        ).cuda()
        print(f"[CrashAngleHead] enabled={True}")
        print(
            f"[CrashAngleHead] hidden_dim={self.args.crash_angle_head_hidden} "
            f"bucket_deg={self.args.crash_angle_bucket_deg} "
            f"bucket_embed_dim={self.args.crash_angle_bucket_embed_dim}"
        )
        count_parameters(head)
        return head

    def _build_crash_aux_regularizer(self):
        if not getattr(self.args, "use_crash_aux_loss", 0):
            print("[CrashAuxLoss] disabled")
            return None
        if self.args.dynamics != "crash":
            raise ValueError("Crash auxiliary loss is only supported for dynamics='crash'.")
        if getattr(self.args, "use_crash_full_physics", 0):
            raise ValueError("Crash auxiliary loss is not supported together with Crash full-physics mode.")
        if (
            getattr(self.args, "crash_hotspot_loss_weight", 0.0) <= 0.0
            and getattr(self.args, "crash_nonneg_loss_weight", 0.0) <= 0.0
        ):
            return None
        regularizer = CrashAuxiliaryRegularizer(
            hotspot_quantile=self.args.crash_aux_hotspot_quantile,
            hotspot_boost=self.args.crash_aux_hotspot_boost,
            nonneg_floor=self.args.crash_aux_nonneg_floor,
            hotspot_weight=self.args.crash_hotspot_loss_weight,
            nonneg_weight=self.args.crash_nonneg_loss_weight,
            use_huber=bool(self.args.crash_aux_use_huber),
        ).cuda()
        print(f"[CrashAuxLoss] enabled={True}")
        print(
            f"[CrashAuxLoss] hotspot_weight={self.args.crash_hotspot_loss_weight} "
            f"nonneg_weight={self.args.crash_nonneg_loss_weight}"
        )
        print(
            f"[CrashAuxLoss] hotspot_quantile={self.args.crash_aux_hotspot_quantile} "
            f"hotspot_boost={self.args.crash_aux_hotspot_boost} "
            f"nonneg_floor={self.args.crash_aux_nonneg_floor}"
        )
        return regularizer

    def _build_parity_head(self):
        if not getattr(self.args, "use_parity_head", 0):
            print("[ParityHead] disabled")
            return None
        if self.args.dynamics not in {"hull", "craft", "crash"}:
            raise ValueError("Parity head currently supports hull, craft, and crash only.")
        if self._use_any_strict_full_physics():
            raise ValueError("Parity head is not supported together with strict full-physics modes.")
        head = ZeroInitParityHead(
            hidden_dim=self.args.n_hidden,
            out_dim=self.args.out_dim,
            head_hidden_dim=self.args.parity_head_hidden,
        ).cuda()
        print(f"[ParityHead] enabled={True}")
        print(f"[ParityHead] hidden_dim={self.args.parity_head_hidden}")
        count_parameters(head)
        return head

    def _build_hodge_projector(self):
        mode = getattr(self.args, "hodge_projector_mode", "off")
        if mode == "off":
            return None
        if self._use_any_strict_full_physics():
            raise ValueError("Hodge projector is not supported together with strict full-physics modes.")
        if mode not in {"eval_only", "train_eval"}:
            raise ValueError("Unsupported hodge_projector_mode")
        if self.args.dynamics != "hull" or self.args.out_dim != 4:
            raise ValueError("Hodge projector is only supported for DTCHull with out_dim=4.")
        return HodgeProjector(
            anchor_count=self.args.hodge_anchor_count,
            graph_k=self.args.hodge_graph_k,
            support_k=self.args.hodge_support_k,
            interp_k=self.args.hodge_interp_k,
            bc_weight=self.args.hodge_bc_weight,
            gauge_weight=self.args.hodge_gauge_weight,
            surface_eps=self.args.hodge_surface_eps,
        ).cuda()

    def _build_condition_consistency(self):
        if not getattr(self.args, "use_condition_consistency", 0):
            print("[ConditionConsistency] disabled")
            return None
        regularizer = ConditionConsistencyRegularizer(
            dynamics=self.args.dynamics,
            noise_scale=self.args.condition_consistency_noise_scale,
            target=self.args.condition_consistency_target,
            detach_reference=bool(self.args.condition_consistency_detach_ref),
        ).cuda()
        print(f"[ConditionConsistency] enabled={True}")
        print(f"[ConditionConsistency] target={self.args.condition_consistency_target}")
        print(f"[ConditionConsistency] noise_scale={self.args.condition_consistency_noise_scale}")
        return regularizer

    def _build_weak_form(self):
        if not getattr(self.args, "use_weak_form", 0):
            return None
        if getattr(self.args, "weak_form_weight", 0.0) <= 0:
            return None
        if self._use_any_strict_full_physics():
            raise ValueError("Weak-form regularization is not supported together with strict full-physics modes.")
        return WeakFormRegularizer(
            dynamics=self.args.dynamics,
            mode=self.args.weak_form_mode,
            k=self.args.weak_form_k,
            subsample=self.args.weak_form_subsample,
            sigma=self.args.weak_form_sigma,
            nu=self.args.weak_form_nu,
            momentum_weight=self.args.weak_form_momentum_weight,
            momentum_normalize=bool(self.args.weak_form_momentum_normalize),
            volume_only=bool(self.args.weak_form_volume_only),
            surface_eps=self.args.weak_form_surface_eps,
        ).cuda()

    def _build_dtchull_physics(self):
        if self._use_any_strict_full_physics():
            return None
        if not getattr(self.args, "use_dtchull_physics", 0):
            return None
        if self.args.dynamics != "hull" or self.args.out_dim != 4:
            raise ValueError("DTCHull physics regularizer is only supported for DTCHull with out_dim=4.")
        if (
            getattr(self.args, "dtchull_wall_weight", 0.0) <= 0
            and getattr(self.args, "dtchull_global_weight", 0.0) <= 0
        ):
            return None
        regularizer = DTCHullPhysicsRegularizer(
            surface_eps=self.args.dtchull_surface_eps,
            wall_weight=self.args.dtchull_wall_weight,
            global_weight=self.args.dtchull_global_weight,
            min_points=self.args.dtchull_global_min_points,
        ).cuda()
        print(f"[DTCHullPhysics] enabled={True}")
        print(
            f"[DTCHullPhysics] wall_weight={self.args.dtchull_wall_weight} "
            f"global_weight={self.args.dtchull_global_weight}"
        )
        print(
            f"[DTCHullPhysics] surface_eps={self.args.dtchull_surface_eps} "
            f"global_min_points={self.args.dtchull_global_min_points}"
        )
        return regularizer

    def _build_light_physics(self):
        if not getattr(self.args, "use_light_physics", 0):
            return None
        if self._use_any_strict_full_physics():
            raise ValueError("Light physics and strict full-physics modes should not be enabled together.")
        if getattr(self.args, "use_dtchull_physics", 0):
            raise ValueError("Light physics and the older DTCHull lightweight regularizer should not be enabled together.")
        if getattr(self.args, "use_weak_form", 0) and getattr(self.args, "weak_form_weight", 0.0) > 0:
            raise ValueError("Light physics and weak-form regularization should not be enabled together.")

        if self.args.dynamics in {"hull", "drivAerml"}:
            regularizer = FluidLightPhysicsRegularizer(
                dynamics=self.args.dynamics,
                k=self.args.light_phys_k,
                candidate_size=self.args.light_phys_candidate_size,
                collocation_size=self.args.light_phys_collocation_size,
                sigma=self.args.light_phys_sigma,
                surface_eps=self.args.light_phys_surface_eps,
                farfield_margin_ratio=self.args.light_phys_farfield_margin_ratio,
                inflow_speed=self.args.light_phys_inflow_speed,
                wake_quantile=self.args.light_phys_wake_quantile,
                flux_sections=self.args.light_phys_flux_sections,
                high_ratio=self.args.light_phys_high_ratio,
                random_ratio=self.args.light_phys_random_ratio,
                residual_power=self.args.light_phys_residual_power,
                score_pde_weight=self.args.light_phys_score_pde_weight,
                score_bc_weight=self.args.light_phys_score_bc_weight,
                score_sup_weight=self.args.light_phys_score_sup_weight,
            ).cuda()
        elif self.args.dynamics in {"nasa", "craft"}:
            symmetry_target = self.args.light_phys_surface_symmetry_target
            if self.args.dynamics == "craft" and symmetry_target == "auto":
                symmetry_target = "latent"
            elif symmetry_target == "auto":
                symmetry_target = "output"
            regularizer = SurfaceLightPhysicsRegularizer(
                dynamics=self.args.dynamics,
                k=self.args.light_phys_k,
                candidate_size=self.args.light_phys_candidate_size,
                collocation_size=self.args.light_phys_collocation_size,
                sigma=self.args.light_phys_sigma,
                high_ratio=self.args.light_phys_high_ratio,
                random_ratio=self.args.light_phys_random_ratio,
                residual_power=self.args.light_phys_residual_power,
                score_sup_weight=self.args.light_phys_score_sup_weight,
                score_grad_weight=self.args.light_phys_score_grad_weight,
                symmetry_target=symmetry_target,
                integral_mode=self.args.light_phys_surface_integral_mode,
            ).cuda()
        elif self.args.dynamics == "crash":
            regularizer = CrashLightPhysicsRegularizer(
                hotspot_quantile=self.args.light_phys_hotspot_quantile,
                hard_ratio=self.args.light_phys_crash_hard_ratio,
                hotspot_boost=self.args.light_phys_hotspot_boost,
                nonneg_floor=self.args.light_phys_nonneg_floor,
            ).cuda()
        else:
            raise ValueError(f"Light physics mode is not supported for dynamics={self.args.dynamics}")

        print(f"[LightPhysics] enabled={True}")
        print(f"[LightPhysics] dynamics={self.args.dynamics}")
        print(
            f"[LightPhysics] candidate={self.args.light_phys_candidate_size} "
            f"collocation={self.args.light_phys_collocation_size} k={self.args.light_phys_k}"
        )
        print(
            f"[LightPhysics] warmup={self.args.light_phys_warmup_epochs} "
            f"lambda_max={self.args.light_phys_lambda_max}"
        )
        return regularizer

    def _build_light_physics_dwa(self):
        if self.light_physics is None:
            return None
        scheduler = EMADynamicWeightAverager(
            term_names=["pde", "bc", "glob"],
            beta=self.args.light_phys_dwa_beta,
            temperature=self.args.light_phys_dwa_temperature,
            target_ratio=self.args.light_phys_match_target_ratio,
            min_scale=self.args.light_phys_match_min_scale,
            max_scale=self.args.light_phys_match_max_scale,
            match_with_lambda=bool(self.args.light_phys_match_with_lambda),
        )
        print(f"[LightPhysics] dwa_beta={self.args.light_phys_dwa_beta} temperature={self.args.light_phys_dwa_temperature}")
        print(
            f"[LightPhysics] match_target_ratio={self.args.light_phys_match_target_ratio} "
            f"match_scale=[{self.args.light_phys_match_min_scale}, {self.args.light_phys_match_max_scale}] "
            f"match_with_lambda={bool(self.args.light_phys_match_with_lambda)}"
        )
        print(f"[LightPhysics] initial_weights={scheduler.get_weights()}")
        return scheduler

    def _build_dtchull_full_physics(self):
        if not getattr(self.args, "use_dtchull_full_physics", 0):
            return None
        if self.args.dynamics != "hull":
            raise ValueError("DTCHull full-physics mode is only supported for dynamics='hull'.")
        if self.args.out_dim < 7:
            raise ValueError(
                "DTCHull full-physics mode expects out_dim >= 7 so the model can predict "
                "[p, ux, uy, uz, alpha, k, omega]."
            )
        regularizer = DTCHullFullPhysicsLoss(
            k=self.args.dtchull_full_k,
            subsample=self.args.dtchull_full_subsample,
            sigma=self.args.dtchull_full_sigma,
            surface_eps=self.args.dtchull_surface_eps,
            continuity_weight=self.args.dtchull_full_continuity_weight,
            alpha_transport_weight=self.args.dtchull_full_alpha_transport_weight,
            momentum_weight=self.args.dtchull_full_momentum_weight,
            komega_weight=self.args.dtchull_full_komega_weight,
            bc_weight=self.args.dtchull_full_bc_weight,
            farfield_weight=self.args.dtchull_full_farfield_weight,
            freesurface_weight=self.args.dtchull_full_freesurface_weight,
            farfield_margin_ratio=self.args.dtchull_full_farfield_margin_ratio,
            interface_band=self.args.dtchull_full_interface_band,
            inflow_speed=self.args.dtchull_full_inflow_speed,
            rho_water=self.args.dtchull_full_rho_water,
            rho_air=self.args.dtchull_full_rho_air,
            mu_water=self.args.dtchull_full_mu_water,
            mu_air=self.args.dtchull_full_mu_air,
            gravity=self.args.dtchull_full_gravity,
            mu_t_max=self.args.dtchull_full_mu_t_max,
        ).cuda()
        print(f"[DTCHullFullPhysics] enabled={True}")
        print(f"[DTCHullFullPhysics] state_dim={self.args.out_dim} obs_dim=4")
        print(
            f"[DTCHullFullPhysics] weights="
            f"(c={self.args.dtchull_full_continuity_weight}, "
            f"a={self.args.dtchull_full_alpha_transport_weight}, "
            f"m={self.args.dtchull_full_momentum_weight}, "
            f"kw={self.args.dtchull_full_komega_weight}, "
            f"bc={self.args.dtchull_full_bc_weight}, "
            f"ff={self.args.dtchull_full_farfield_weight}, "
            f"fs={self.args.dtchull_full_freesurface_weight})"
        )
        return regularizer

    def _build_nasa_full_physics(self):
        if not getattr(self.args, "use_nasa_full_physics", 0):
            return None
        if self.args.dynamics != "nasa":
            raise ValueError("NASA full-physics mode is only supported for dynamics='nasa'.")
        if self.args.out_dim < 8:
            raise ValueError("NASA full-physics mode expects out_dim >= 8 for [rho,u,p,T,k,omega].")
        regularizer = NASAFullPhysicsLoss(
            k=self.args.nasa_full_k,
            subsample=self.args.nasa_full_subsample,
            sigma=self.args.nasa_full_sigma,
            continuity_weight=self.args.nasa_full_continuity_weight,
            momentum_weight=self.args.nasa_full_momentum_weight,
            energy_weight=self.args.nasa_full_energy_weight,
            eos_weight=self.args.nasa_full_eos_weight,
            wall_weight=self.args.nasa_full_wall_weight,
            farfield_weight=self.args.nasa_full_farfield_weight,
            entropy_weight=self.args.nasa_full_entropy_weight,
            farfield_margin_ratio=self.args.nasa_full_farfield_margin_ratio,
            gamma=self.args.nasa_full_gamma,
            gas_constant=self.args.nasa_full_gas_constant,
            mu_laminar=self.args.nasa_full_mu_laminar,
            prandtl=self.args.nasa_full_prandtl,
            rho_inf=self.args.nasa_full_rho_inf,
            temp_inf=self.args.nasa_full_temp_inf,
            p_inf=self.args.nasa_full_p_inf,
            freestream_speed_scale=self.args.nasa_full_freestream_speed_scale,
        ).cuda()
        print(f"[NASAFullPhysics] enabled={True}")
        print(f"[NASAFullPhysics] state_dim={self.args.out_dim} obs_dim=1")
        return regularizer

    def _build_aircraft_full_physics(self):
        if not getattr(self.args, "use_aircraft_full_physics", 0):
            return None
        if self.args.dynamics != "craft":
            raise ValueError("AirCraft full-physics mode is only supported for dynamics='craft'.")
        if self.args.out_dim < 14:
            raise ValueError(
                "AirCraft full-physics mode expects out_dim >= 14 for [obs6, rho, u, p, T, k, omega]."
            )
        regularizer = AirCraftFullPhysicsLoss(
            k=self.args.aircraft_full_k,
            subsample=self.args.aircraft_full_subsample,
            sigma=self.args.aircraft_full_sigma,
            continuity_weight=self.args.aircraft_full_continuity_weight,
            momentum_weight=self.args.aircraft_full_momentum_weight,
            energy_weight=self.args.aircraft_full_energy_weight,
            eos_weight=self.args.aircraft_full_eos_weight,
            wall_weight=self.args.aircraft_full_wall_weight,
            farfield_weight=self.args.aircraft_full_farfield_weight,
            farfield_margin_ratio=self.args.aircraft_full_farfield_margin_ratio,
            gamma=self.args.aircraft_full_gamma,
            gas_constant=self.args.aircraft_full_gas_constant,
            mu_laminar=self.args.aircraft_full_mu_laminar,
            prandtl=self.args.aircraft_full_prandtl,
            rho_inf=self.args.aircraft_full_rho_inf,
            temp_inf=self.args.aircraft_full_temp_inf,
            p_inf=self.args.aircraft_full_p_inf,
            freestream_speed_scale=self.args.aircraft_full_freestream_speed_scale,
        ).cuda()
        print(f"[AirCraftFullPhysics] enabled={True}")
        print(f"[AirCraftFullPhysics] state_dim={self.args.out_dim} obs_mode={self.args.aircraft_full_observation_mode}")
        return regularizer

    def _build_crash_full_physics(self):
        if not getattr(self.args, "use_crash_full_physics", 0):
            return None
        if self.args.dynamics != "crash":
            raise ValueError("Crash full-physics mode is only supported for dynamics='crash'.")
        expected_dim = int(self.args.crash_full_steps) * 13
        if self.args.out_dim < expected_dim:
            raise ValueError(
                f"Crash full-physics mode expects out_dim >= {expected_dim} for "
                f"{self.args.crash_full_steps} time steps of 13D state."
            )
        regularizer = CrashFullPhysicsLoss(
            num_steps=self.args.crash_full_steps,
            k=self.args.crash_full_k,
            subsample=self.args.crash_full_subsample,
            sigma=self.args.crash_full_sigma,
            kinematic_weight=self.args.crash_full_kinematic_weight,
            momentum_weight=self.args.crash_full_momentum_weight,
            constitutive_weight=self.args.crash_full_constitutive_weight,
            init_weight=self.args.crash_full_init_weight,
            contact_weight=self.args.crash_full_contact_weight,
            rho=self.args.crash_full_rho,
            youngs_modulus=self.args.crash_full_youngs_modulus,
            impact_speed=self.args.crash_full_impact_speed,
            max_soft_beta=self.args.crash_full_softmax_beta,
            contact_front_quantile=self.args.crash_full_contact_front_quantile,
        ).cuda()
        print(f"[CrashFullPhysics] enabled={True}")
        print(f"[CrashFullPhysics] state_dim={self.args.out_dim} steps={self.args.crash_full_steps}")
        return regularizer

    def _use_any_strict_full_physics(self):
        return bool(
            getattr(self.args, "use_dtchull_full_physics", 0)
            or getattr(self.args, "use_nasa_full_physics", 0)
            or getattr(self.args, "use_aircraft_full_physics", 0)
            or getattr(self.args, "use_crash_full_physics", 0)
        )

    def _crash_target_transform(self):
        if self.args.dynamics != "crash":
            return None
        return getattr(self.dataset, "target_transform", None)

    def _has_crash_target_transform(self) -> bool:
        transform = self._crash_target_transform()
        return transform is not None and getattr(transform, "mode", "none") != "none"

    def _decode_crash_target_space(self, tensor: torch.Tensor):
        if tensor is None or not self._has_crash_target_transform():
            return tensor
        return self._crash_target_transform().decode(tensor)

    def _select_prompt_component(self, source: str, fallback_prompt: torch.Tensor):
        source = str(source or "auto").lower()
        components = getattr(self, "_last_prompt_components", {})
        if source in {"auto", "backbone", "used"}:
            return fallback_prompt
        if source in components and components[source] is not None:
            return components[source]
        if source.endswith("_detached"):
            base_source = source[: -len("_detached")]
            if base_source in components and components[base_source] is not None:
                return components[base_source].detach()
        supported = [
            "auto",
            "backbone",
            "manual",
            "manual_detached",
            "learnable",
            "learnable_detached",
            "fused",
            "fused_detached",
        ]
        raise ValueError(
            f"Unsupported or unavailable prompt source '{source}'. "
            f"Available components={list(components.keys())}; supported={supported}."
        )

    def _build_prompt(self, x, cond):
        if cond.ndim == 2:
            cond = cond.unsqueeze(1)
        prompt_stats = {}
        self._last_prompt_components = {}
        if self.learnable_dynamics_prompt is not None:
            try:
                ensure_module_finite("build_prompt.learnable_prompt_pre_forward", self.learnable_dynamics_prompt)
            except RuntimeError:
                if hasattr(self.learnable_dynamics_prompt, "reset_parameters"):
                    self.learnable_dynamics_prompt.reset_parameters()
                ensure_module_finite("build_prompt.learnable_prompt_pre_forward_reset", self.learnable_dynamics_prompt)
            manual_prompt = self.prompt_builder(x, cond)
            learnable_prompt = self.learnable_dynamics_prompt(x, cond)
            prompt_delta = learnable_prompt - manual_prompt
            fused_prompt = None
            if self.learnable_prompt_fusion is not None:
                try:
                    ensure_module_finite("build_prompt.learnable_prompt_fusion_pre_forward", self.learnable_prompt_fusion)
                except RuntimeError:
                    if hasattr(self.learnable_prompt_fusion, "reset_parameters"):
                        self.learnable_prompt_fusion.reset_parameters()
                    ensure_module_finite("build_prompt.learnable_prompt_fusion_pre_forward_reset", self.learnable_prompt_fusion)
                prompt, fusion_stats = self.learnable_prompt_fusion(
                    x,
                    cond,
                    manual_prompt,
                    learnable_prompt,
                    return_stats=True,
                )
                fused_prompt = prompt
                prompt_stats.update(fusion_stats)
            else:
                prompt = learnable_prompt
            self._last_prompt_components = {
                "manual": manual_prompt,
                "learnable": learnable_prompt,
                "fused": fused_prompt,
                "manual_prompt": manual_prompt,
                "learnable_prompt": learnable_prompt,
                "fused_prompt": fused_prompt,
                "prompt_delta": prompt_delta,
            }
            backbone_source = getattr(self.args, "backbone_prompt_source", "auto")
            if str(backbone_source).lower() != "auto":
                prompt = self._select_prompt_component(backbone_source, prompt)
            self._last_prompt_components["backbone"] = prompt
            self._last_prompt_components["backbone_prompt"] = prompt
            if not torch.isfinite(prompt).all():
                self._raise_nonfinite(
                    "build_prompt",
                    x=x,
                    cond=cond,
                    manual_prompt=manual_prompt,
                    learnable_prompt=learnable_prompt,
                    prompt_delta=prompt_delta,
                    fused_prompt=prompt,
                )
        else:
            prompt = self.prompt_builder(x, cond)
            self._last_prompt_components = {
                "manual": prompt,
                "backbone": prompt,
                "manual_prompt": prompt,
                "learnable_prompt": None,
                "fused_prompt": None,
                "backbone_prompt": prompt,
                "prompt_delta": torch.zeros_like(prompt),
            }
            backbone_source = str(getattr(self.args, "backbone_prompt_source", "auto")).lower()
            if backbone_source not in {"auto", "manual", "manual_detached", "backbone", "used"}:
                raise ValueError(
                    f"backbone_prompt_source='{backbone_source}' requires use_learnable_dynamics_prompt=1."
                )
            if backbone_source == "manual_detached":
                prompt = prompt.detach()
                self._last_prompt_components["backbone"] = prompt
                self._last_prompt_components["backbone_prompt"] = prompt
            if not torch.isfinite(prompt).all():
                self._raise_nonfinite(
                    "build_prompt_manual",
                    x=x,
                    cond=cond,
                    manual_prompt=prompt,
                )
        if self.prompt_calibrator is not None:
            prompt, calibrator_stats = self.prompt_calibrator(x, cond, prompt, return_stats=True)
            prompt_stats.update(calibrator_stats)
        if self.local_dynamics_nonlocal is not None:
            prompt, _, local_stats = self.local_dynamics_nonlocal(
                point_features=x,
                cond=cond,
                base_prompt=prompt,
                prompt_builder=self.prompt_builder,
                return_stats=True,
            )
            prompt_stats.update(local_stats)
        if self.prompt_adapter is not None:
            prompt = self.prompt_adapter(x, prompt)
        self._last_prompt_stats = prompt_stats
        return prompt

    def _retrieval_backbone(self):
        if self.condition_adapter is not None:
            return self.condition_adapter.backbone
        return self.model

    def _get_train_dataset_tensors(self):
        if not hasattr(self.train_loader.dataset, "tensors"):
            raise ValueError("Retrieval modules require TensorDataset-backed loaders.")
        return self.train_loader.dataset.tensors

    def _build_prompt_dataset(self, pos, cond):
        if pos.shape[0] == 0:
            return torch.empty(pos.shape[0], pos.shape[1], 4, dtype=pos.dtype)

        device = next(self.model.parameters()).device
        batch_size = max(1, int(getattr(self.args, "retrieval_hidden_batch_size", 1)))
        prompts = []
        with torch.no_grad():
            for start in range(0, pos.shape[0], batch_size):
                end = start + batch_size
                batch_pos = pos[start:end].to(device)
                batch_cond = cond[start:end].to(device)
                prompts.append(self._build_prompt(batch_pos, batch_cond).cpu())
        return torch.cat(prompts, dim=0)

    def _augment_retrieval_features(self, pos, fx, cond):
        prompt = self._build_prompt_dataset(pos, cond)
        spatial = pos[:, :, :3]
        if self.args.fun_dim == 0:
            return spatial, None, prompt
        return spatial, torch.cat((fx, prompt), dim=-1), prompt

    def _ensure_retrieval_index(self):
        if not (self.use_retrieval_prior or self.use_retrieval_adapter):
            return
        if self.retrieval_index is not None:
            return

        train_pos, train_fx, train_cond, train_y = self._get_train_dataset_tensors()
        _, retrieval_fx, _ = self._augment_retrieval_features(
            train_pos.float(),
            train_fx.float(),
            train_cond.float(),
        )
        retrieval_model = self._retrieval_backbone() if self.args.retrieval_embed == "frozen_hidden" else None
        self.retrieval_index = load_or_build_retrieval_index(
            path=self.args.retrieval_index_path,
            pos=train_pos.float(),
            fx=retrieval_fx,
            cond=train_cond.float(),
            y=train_y.float(),
            embed_mode=self.args.retrieval_embed,
            model=retrieval_model,
            pairwise_bins=self.args.retrieval_pairwise_bins,
        )
        print(f"[Retrieval] index ready with embed_mode={self.retrieval_index.embed_mode}")

    def _build_retrieval_context(self, topk_indices, weights, device):
        retrieval_model = self._retrieval_backbone()
        demo_pos, demo_fx, _, demo_field_stats, _ = self.retrieval_index.get_demo_tensors(topk_indices)
        demo_pos = demo_pos.to(device)
        demo_fx = None if demo_fx is None else demo_fx.to(device)
        demo_field_stats = demo_field_stats.to(device)
        demo_tokens = retrieval_model.encode_demo_tokens(
            demo_pos[:, :, :3],
            demo_fx,
            field_stats=demo_field_stats,
        )
        demo_tokens = demo_tokens.reshape(topk_indices.shape[0], topk_indices.shape[1], -1)
        return demo_tokens * weights.to(device).unsqueeze(-1)

    def _build_model_inputs(self, pos, fx, cond):
        prompt_stats = {}
        if self.crash_aligned_prompt is not None:
            pos, fx, base_prompt, _, align_stats = self.crash_aligned_prompt(
                pos,
                fx,
                cond,
                return_stats=True,
            )
            prompt_stats.update(align_stats)
        else:
            base_prompt = self._build_prompt(pos, cond)
            prompt_stats.update(getattr(self, "_last_prompt_stats", {}))
        retrieval_fx = None if self.args.fun_dim == 0 else torch.cat((fx, base_prompt), dim=-1)
        retrieval_meta = None
        if self.use_retrieval_prior or self.use_retrieval_adapter:
            self._ensure_retrieval_index()
            retrieval_meta = compute_retrieval_neighbors(
                self.args,
                pos=pos.float(),
                fx=None if retrieval_fx is None else retrieval_fx.float(),
                cond=cond.float(),
                retrieval_index=self.retrieval_index,
                model=self._retrieval_backbone() if self.args.retrieval_embed == "frozen_hidden" else None,
            )

        cond_for_model = cond
        prompt = base_prompt
        prompt_delta = getattr(self, "_last_prompt_components", {}).get("prompt_delta", None)
        if self.use_retrieval_prior:
            cond_for_model, prompt_override = apply_retrieval_prior(
                self.args,
                pos,
                cond,
                self._build_prompt,
                self.retrieval_index,
                retrieval_meta["topk_indices"],
                retrieval_meta["weights"],
            )
            if prompt_override is not None:
                prompt = prompt_override
            elif cond_for_model is not cond:
                prompt = self._build_prompt(pos, cond_for_model)

        model_fx = None if self.args.fun_dim == 0 else torch.cat((fx, prompt), dim=-1)
        frame_rotation = None
        frame_pos = pos
        frame_fx = fx
        if getattr(self.args, "use_condition_frame", 0):
            frame_rotation = build_condition_frame(cond_for_model, self.args.dynamics, dtype=pos.dtype, device=pos.device)
            frame_pos = transform_position_features(pos, frame_rotation)
            if fx is not None:
                frame_fx = transform_position_features(fx, frame_rotation)
            prompt = rotate_prompt(prompt, frame_rotation)
            if prompt_delta is not None:
                prompt_delta = rotate_prompt(prompt_delta, frame_rotation)
                self._last_prompt_components["prompt_delta"] = prompt_delta
            model_fx = None if self.args.fun_dim == 0 else torch.cat((frame_fx, prompt), dim=-1)
        retrieval_context = None
        if self.use_retrieval_adapter:
            retrieval_context = self._build_retrieval_context(
                retrieval_meta["topk_indices"],
                retrieval_meta["weights"],
                pos.device,
            )
        return frame_pos[:, :, :3], model_fx, cond_for_model, prompt, retrieval_context, prompt_stats, frame_rotation, frame_pos, frame_fx

    @staticmethod
    def _set_module_grad(module, enabled: bool):
        if module is None:
            return
        for param in module.parameters():
            param.requires_grad = enabled

    def _set_backbone_output_head_grad(self, enabled: bool):
        last_block = self.model.blocks[-1]
        for name in ["ln_3", "mlp2", "out"]:
            module = getattr(last_block, name, None)
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad = enabled

    def _restore_default_trainability(self):
        self._set_module_grad(self.model, True)
        self._set_module_grad(self.learnable_dynamics_prompt, True)
        self._set_module_grad(self.learnable_prompt_fusion, True)
        self._set_module_grad(self.rff_spectral_branch, True)
        self._set_module_grad(self.patch_spectral_adapter, True)
        self._set_module_grad(self.prompt_calibrator, True)
        self._set_module_grad(self.local_dynamics_nonlocal, True)
        self._set_module_grad(self.prompt_adapter, True)
        self._set_module_grad(self.condition_adapter, True)
        self._set_module_grad(self.output_residual_head, True)
        self._set_module_grad(self.intermediate_base_head, True)
        self._set_module_grad(self.drivaer_pressure_adapter, True)
        self._set_module_grad(self.crash_angle_head, True)
        self._set_module_grad(self.parity_head, True)
        self._set_module_grad(self.crash_aligned_prompt, True)
        self._set_retrieval_module_grad(True)

    def _set_crash_aligned_prompt_stage(self, epoch: int) -> bool:
        if self.crash_aligned_prompt is None:
            self._crash_aligned_stage = None
            return False

        head_only_epochs = max(0, int(getattr(self.args, "crash_align_head_only_epochs", 0)))
        if epoch >= head_only_epochs:
            if self._crash_aligned_stage != "joint_finetune":
                self._crash_aligned_stage = "joint_finetune"
                print("[CrashAlignedPrompt] stage=joint_finetune")
            return False

        self._set_module_grad(self.model, False)
        self._set_module_grad(self.learnable_dynamics_prompt, False)
        self._set_module_grad(self.learnable_prompt_fusion, False)
        self._set_module_grad(self.patch_spectral_adapter, False)
        self._set_module_grad(self.prompt_calibrator, False)
        self._set_module_grad(self.local_dynamics_nonlocal, False)
        self._set_module_grad(self.prompt_adapter, False)
        self._set_module_grad(self.condition_adapter, False)
        self._set_module_grad(self.output_residual_head, False)
        self._set_module_grad(self.intermediate_base_head, False)
        self._set_module_grad(self.drivaer_pressure_adapter, False)
        self._set_module_grad(self.crash_angle_head, False)
        self._set_module_grad(self.parity_head, False)
        self._set_retrieval_module_grad(False)

        self._set_module_grad(self.crash_aligned_prompt, True)
        self._set_backbone_output_head_grad(True)

        if self._crash_aligned_stage != "head_only":
            self._crash_aligned_stage = "head_only"
            print("[CrashAlignedPrompt] stage=head_only")
            print("[CrashAlignedPrompt] trainable=(a, alpha, b) + output head")
        return True

    def _set_condition_adapter_stage(self, epoch):
        if self.condition_adapter is None:
            return

        freeze_epochs = max(0, int(getattr(self.args, "freeze_backbone_epochs", 0)))
        partial_epochs = max(0, int(getattr(self.args, "partial_unfreeze_epochs", 0)))
        if epoch < freeze_epochs:
            stage = "adapter_only"
            self.condition_adapter.freeze_backbone(train_head=True)
        elif epoch < freeze_epochs + partial_epochs:
            stage = "partial_unfreeze"
            self.condition_adapter.unfreeze_last_k_blocks(
                self.args.partial_unfreeze_last_k,
                train_head=True,
            )
        else:
            stage = "joint_finetune"
            self.condition_adapter.unfreeze_all_backbone()

        # Adapters and any extra downstream modules should always remain trainable.
        for param in self.condition_adapter.adapters.parameters():
            param.requires_grad = True
        self._set_retrieval_module_grad(True)

        if stage != self._adapter_stage:
            self._adapter_stage = stage
            print(f"[ConditionAdapter] stage={stage}")
            print(f"[ConditionAdapter] trainable_backbone_blocks={self.condition_adapter.trainable_block_indices()}")
            count_parameters(self.condition_adapter)

    def _set_rff_spectral_stage(self) -> bool:
        if self.rff_spectral_branch is None:
            self._rff_spectral_stage = None
            return False
        mode = getattr(self.args, "rff_spectral_train_mode", "spectral_only")
        if mode == "joint_finetune":
            if self._rff_spectral_stage != "joint_finetune":
                self._rff_spectral_stage = "joint_finetune"
                print("[RFFSpectral] stage=joint_finetune")
                print("[RFFSpectral] trainable_modules=[backbone, adapter, rff_spectral_branch]")
            return False
        if mode != "spectral_only":
            raise ValueError("rff_spectral_train_mode must be one of ['spectral_only', 'joint_finetune'].")

        self._set_module_grad(self.model, False)
        self._set_module_grad(self.learnable_dynamics_prompt, False)
        self._set_module_grad(self.learnable_prompt_fusion, False)
        self._set_module_grad(self.prompt_calibrator, False)
        self._set_module_grad(self.patch_spectral_adapter, False)
        self._set_module_grad(self.local_dynamics_nonlocal, False)
        self._set_module_grad(self.prompt_adapter, False)
        self._set_module_grad(self.condition_adapter, False)
        self._set_module_grad(self.output_residual_head, False)
        self._set_module_grad(self.intermediate_base_head, False)
        self._set_module_grad(self.drivaer_pressure_adapter, False)
        self._set_module_grad(self.crash_angle_head, False)
        self._set_module_grad(self.parity_head, False)
        self._set_module_grad(self.crash_aligned_prompt, False)
        self._set_retrieval_module_grad(False)
        self._set_module_grad(self.rff_spectral_branch, True)

        if self._rff_spectral_stage != "spectral_only":
            self._rff_spectral_stage = "spectral_only"
            print("[RFFSpectral] stage=spectral_only")
            print("[RFFSpectral] trainable_modules=[rff_spectral_branch]")
            count_parameters(self.rff_spectral_branch)
        return True

    def _set_patch_spectral_stage(self) -> bool:
        if self.patch_spectral_adapter is None:
            return False
        mode = getattr(self.args, "patch_spectral_train_mode", "joint_finetune")
        if mode == "joint_finetune":
            return False
        if mode != "spectral_only":
            raise ValueError("patch_spectral_train_mode must be one of ['joint_finetune', 'spectral_only'].")

        self._set_module_grad(self.model, False)
        self._set_module_grad(self.learnable_dynamics_prompt, False)
        self._set_module_grad(self.learnable_prompt_fusion, False)
        self._set_module_grad(self.rff_spectral_branch, False)
        self._set_module_grad(self.prompt_calibrator, False)
        self._set_module_grad(self.local_dynamics_nonlocal, False)
        self._set_module_grad(self.prompt_adapter, False)
        self._set_module_grad(self.condition_adapter, False)
        self._set_module_grad(self.output_residual_head, False)
        self._set_module_grad(self.intermediate_base_head, False)
        self._set_module_grad(self.drivaer_pressure_adapter, False)
        self._set_module_grad(self.crash_angle_head, False)
        self._set_module_grad(self.parity_head, False)
        self._set_module_grad(self.crash_aligned_prompt, False)
        self._set_retrieval_module_grad(False)
        self._set_module_grad(self.patch_spectral_adapter, True)

        if getattr(self, "_patch_spectral_stage", None) != "spectral_only":
            self._patch_spectral_stage = "spectral_only"
            print("[PatchSpectral] stage=spectral_only")
            print("[PatchSpectral] trainable_modules=[patch_spectral_adapter]")
            count_parameters(self.patch_spectral_adapter)
        return True

    def _set_retrieval_module_grad(self, enabled: bool) -> None:
        backbone = self._retrieval_backbone()
        for module_name in [
            "retrieval_adapter",
            "demo_hidden_proj",
            "demo_label_proj",
            "demo_token_proj",
        ]:
            module = getattr(backbone, module_name, None)
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad = enabled

    def _build_condition_features(self, pos, fx, cond, prompt, y=None, prompt_delta=None):
        batch = {
            "pos": pos,
            "fx": fx,
            "cond": cond,
            "y": y,
            "prompt": prompt,
            "prompt_delta": prompt_delta,
        }
        if self.condition_adapter is not None and self._condition_adapter_routing == "hierarchical":
            feature_groups = pack_condition_feature_groups(batch, self.args)
            role_features = {}
            for role in sorted(set(self.condition_adapter.layer_roles.values())):
                role_features[role] = combine_condition_feature_groups(feature_groups, role)
            return role_features
        cond_feats = pack_condition_features(batch, self.args)
        return cond_feats

    def _optimizer_param_groups(self):
        backbone = self.model if self.condition_adapter is None else self.condition_adapter.backbone
        backbone_lr = float(self.args.lr) * float(getattr(self.args, "backbone_lr_scale", 1.0))

        backbone_params = []
        extra_params = []
        seen = set()

        def collect(params, bucket):
            for param in params:
                if id(param) in seen:
                    continue
                seen.add(id(param))
                bucket.append(param)

        collect(backbone.parameters(), backbone_params)
        if self.condition_adapter is not None:
            collect(self.condition_adapter.adapters.parameters(), extra_params)
        for module in [
            self.learnable_dynamics_prompt,
            self.learnable_prompt_fusion,
            self.rff_spectral_branch,
            self.patch_spectral_adapter,
            self.crash_aligned_prompt,
            self.local_dynamics_nonlocal,
            self.prompt_calibrator,
            self.prompt_adapter,
            self.output_residual_head,
            self.intermediate_base_head,
            self.drivaer_pressure_adapter,
            self.crash_angle_head,
            self.parity_head,
        ]:
            if module is not None:
                collect(module.parameters(), extra_params)

        param_groups = []
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": backbone_lr})
        if extra_params:
            param_groups.append({"params": extra_params, "lr": float(self.args.lr)})
        return param_groups

    def _forward_model_with_hidden(self, pos_xyz, fx, retrieval_context=None):
        active_backbone = self.model if self.condition_adapter is None else self.condition_adapter.backbone
        self._ensure_final_block_head_finite(active_backbone, "forward_model")
        spectral_deltas = self._cached_spectral_deltas
        patch_spectral_z = self._cached_patch_spectral_z
        intermediate_hidden = None
        base_layer_indices = set()
        if getattr(self.args, "use_intermediate_base_head", 0):
            base_layer_indices.add(int(getattr(self.args, "intermediate_base_layer", -1)))
            extra_layers_text = str(getattr(self.args, "intermediate_base_extra_layers", "")).strip()
            if extra_layers_text:
                base_layer_indices.update(
                    int(value.strip()) for value in extra_layers_text.split(",") if value.strip()
                )
            intermediate_hidden = {}
        if self.condition_adapter is None:
            hidden = self._embed_backbone(self.model, pos_xyz, fx)
            patch_stats = {}
            patch_delta_terms = []
            for idx, block in enumerate(self.model.blocks[:-1]):
                if self.model.args.checkpoint:
                    hidden = torch.utils.checkpoint.checkpoint(block, hidden)
                else:
                    hidden = block(hidden)
                if idx == 0 and retrieval_context is not None and getattr(self.model, "use_retrieval_adapter", False):
                    hidden = self.model.fuse_retrieval_context(hidden, retrieval_context)
                if spectral_deltas is not None and idx in spectral_deltas:
                    hidden = hidden + spectral_deltas[idx]
                if (
                    self.patch_spectral_adapter is not None
                    and patch_spectral_z is not None
                    and self.patch_spectral_adapter.output_mode == "hidden"
                    and str(idx) in self.patch_spectral_adapter.fusions
                ):
                    hidden, patch_delta, patch_gate = self.patch_spectral_adapter.fuse(
                        idx,
                        hidden,
                        patch_spectral_z,
                        return_gate=True,
                    )
                    patch_delta_l2 = patch_delta.pow(2).mean()
                    patch_stats[f"patch_spectral_delta_l2_{idx}"] = patch_delta_l2
                    patch_delta_terms.append(patch_delta_l2)
                    if patch_gate is not None:
                        patch_stats[f"patch_spectral_gate_mean_{idx}"] = patch_gate.mean()
                if idx in base_layer_indices:
                    intermediate_hidden[idx] = hidden
            penultimate = hidden
            final_block = self.model.blocks[-1]
            if self.model.args.checkpoint:
                out = torch.utils.checkpoint.checkpoint(final_block, penultimate)
            else:
                out = final_block(penultimate)
            if patch_delta_terms:
                patch_stats["patch_spectral_fusion_l2"] = torch.stack(patch_delta_terms).mean()
                gate_terms = [
                    value
                    for key, value in patch_stats.items()
                    if key.startswith("patch_spectral_gate_mean_")
                ]
                if gate_terms:
                    patch_stats["patch_spectral_gate_mean"] = torch.stack(gate_terms).mean()
            return out, penultimate, intermediate_hidden, patch_stats

        cond_feats = self._cached_cond_feats
        want_adapter_stats = getattr(self, "_want_adapter_stats", False)
        try:
            ensure_condition_adapter_finite("forward_model.condition_adapter_pre_forward", self.condition_adapter.adapters)
        except RuntimeError:
            for adapter in self.condition_adapter.adapters.values():
                if hasattr(adapter, "reset_parameters"):
                    adapter.reset_parameters(zero_init=True)
            ensure_condition_adapter_finite("forward_model.condition_adapter_pre_forward_reset", self.condition_adapter.adapters)
        if want_adapter_stats:
            out, penultimate, adapter_stats = self.condition_adapter.forward_with_cond_features(
                pos_xyz,
                fx,
                cond_feats,
                retrieval_context=retrieval_context,
                spectral_deltas=spectral_deltas,
                return_adapter_stats=True,
            )
            return out, penultimate, None, adapter_stats
        out, penultimate = self.condition_adapter.forward_with_cond_features(
            pos_xyz,
            fx,
            cond_feats,
            retrieval_context=retrieval_context,
            spectral_deltas=spectral_deltas,
            return_adapter_stats=False,
        )
        return out, penultimate, None, {}

    def _forward_aux_raw_state(self, pos, cond):
        saved_prompt = getattr(self, "_cached_prompt_used", None)
        saved_prompt_delta = getattr(self, "_cached_prompt_delta", None)
        saved_cond_feats = getattr(self, "_cached_cond_feats", None)
        saved_want_stats = getattr(self, "_want_adapter_stats", False)
        try:
            fx = pos
            spatial, model_fx, cond_for_model, prompt_used, retrieval_context, _ = self._build_model_inputs(pos, fx, cond)
            self._cached_prompt_used = prompt_used
            prompt_delta = getattr(self, "_last_prompt_components", {}).get("prompt_delta", None)
            self._cached_prompt_delta = prompt_delta
            self._cached_cond_feats = None
            self._want_adapter_stats = False
            if self.condition_adapter is not None:
                self._cached_cond_feats = self._build_condition_features(
                    pos,
                    fx,
                    cond_for_model,
                    prompt_used,
                    y=None,
                    prompt_delta=prompt_delta,
                )
            out, _, _, _ = self._forward_model_with_hidden(spatial, model_fx, retrieval_context=retrieval_context)
            return out, prompt_used, cond_for_model
        finally:
            self._cached_prompt_used = saved_prompt
            self._cached_prompt_delta = saved_prompt_delta
            self._cached_cond_feats = saved_cond_feats
            self._want_adapter_stats = saved_want_stats

    def _light_physics_lambda(self, epoch: int) -> float:
        warmup = max(0, int(getattr(self.args, "light_phys_warmup_epochs", 0)))
        lambda_max = float(getattr(self.args, "light_phys_lambda_max", 0.0))
        if warmup <= 0:
            return lambda_max
        return lambda_max * min(1.0, float(epoch + 1) / float(warmup))

    def _light_physics_weights(self) -> Dict[str, float]:
        if self.light_physics_dwa is None:
            return {"pde": 1.0 / 3.0, "bc": 1.0 / 3.0, "glob": 1.0 / 3.0}
        return self.light_physics_dwa.get_weights()

    def _surface_mirror_forward(self, pos, fx, cond):
        out, _, hidden = self._forward_batch(
            pos,
            fx,
            cond,
            y=None,
            decode_target=False,
            apply_hodge=False,
            return_hidden=True,
        )
        return out, hidden

    def _compute_light_physics_terms(self, pos, fx, cond, out, y, penultimate, prompt):
        if self.light_physics is None:
            return None
        if self.args.dynamics in {"hull", "drivAerml"}:
            return self.light_physics(pos, out, y, prompt)
        if self.args.dynamics in {"nasa", "craft"}:
            return self.light_physics(
                pos,
                fx,
                cond,
                out,
                y,
                penultimate,
                mirror_forward_fn=self._surface_mirror_forward,
            )
        if self.args.dynamics == "crash":
            out_eval = self._decode_crash_target_space(out)
            y_eval = self._decode_crash_target_space(y)
            return self.light_physics(
                pos,
                fx,
                cond,
                out_eval,
                y_eval,
                mirror_forward_fn=self._surface_mirror_forward,
            )
        return None

    def _embed_backbone(self, backbone, x, fx):
        if backbone.args.geotype == "unstructured":
            if fx is not None:
                hidden = torch.cat((x, fx), dim=-1)
                hidden = backbone.preprocess(hidden)
            else:
                hidden = backbone.preprocess(x)
            return hidden + backbone.placeholder[None, None, :]
        if backbone.args.unified_pos:
            x = backbone.pos.repeat(x.shape[0], 1, 1)
        if fx is not None:
            hidden = torch.cat((x, fx), dim=-1)
            hidden = backbone.preprocess(hidden)
        else:
            hidden = backbone.preprocess(x)
        return hidden + backbone.placeholder[None, None, :]

    def _should_apply_hodge(self, split):
        if self.hodge_projector is None:
            return False
        if self.args.hodge_projector_mode == "train_eval":
            return True
        if self.args.hodge_projector_mode == "eval_only":
            return split != "train"
        return False

    def _maybe_project_output(self, pos, out, apply_hodge):
        if not apply_hodge:
            return out, {}
        return self.hodge_projector(pos[:, :, :7], out)

    def _forward_batch(
        self,
        pos,
        fx,
        cond,
        y=None,
        decode_target=False,
        apply_hodge=False,
        return_stats=False,
        return_hidden=False,
    ):
        spatial, model_fx, cond_for_model, prompt_used, retrieval_context, prompt_stats, frame_rotation, frame_pos, frame_fx = self._build_model_inputs(pos, fx, cond)
        self._ensure_finite(
            "build_model_inputs",
            pos=pos,
            fx=fx,
            cond=cond,
            spatial=spatial,
            model_fx=model_fx,
            cond_for_model=cond_for_model,
            prompt_used=prompt_used,
            frame_pos=frame_pos,
            frame_fx=frame_fx,
        )
        aux_stats = {}
        aux_stats.update(prompt_stats)
        self._cached_prompt_used = prompt_used
        prompt_delta = getattr(self, "_last_prompt_components", {}).get("prompt_delta", None)
        self._cached_prompt_delta = prompt_delta
        self._cached_frame_rotation = frame_rotation
        self._cached_cond_feats = None
        self._cached_spectral_deltas = None
        self._cached_spectral_output_delta = None
        self._cached_patch_spectral_z = None
        self._cached_patch_spectral_prompt = None
        self._cached_patch_spectral_stats = {}
        self._cached_intermediate_hidden = None
        self._want_adapter_stats = (return_stats or self.args.lambda_adapter > 0)
        if self.condition_adapter is not None:
            self._cached_cond_feats = self._build_condition_features(
                frame_pos,
                frame_fx,
                cond_for_model,
                prompt_used,
                y=y,
                prompt_delta=prompt_delta,
            )
        if self.rff_spectral_branch is not None:
            spectral_deltas, spectral_output_delta, spectral_stats = self.rff_spectral_branch(
                frame_pos,
                frame_fx,
                cond_for_model,
            )
            self._cached_spectral_deltas = spectral_deltas
            self._cached_spectral_output_delta = spectral_output_delta
            aux_stats.update(spectral_stats)
        if self.patch_spectral_adapter is not None:
            patch_prompt_source = getattr(self.args, "patch_spectral_prompt_source", "backbone")
            patch_prompt = self._select_prompt_component(patch_prompt_source, prompt_used)
            if not torch.isfinite(patch_prompt).all():
                self._raise_nonfinite(
                    "patch_spectral_prompt",
                    prompt_used=prompt_used,
                    patch_prompt=patch_prompt,
                )
            patch_z, patch_stats = self.patch_spectral_adapter(pos, cond_for_model, prompt=patch_prompt)
            self._cached_patch_spectral_prompt = patch_prompt
            self._cached_patch_spectral_z = patch_z
            self._cached_patch_spectral_stats = patch_stats
            aux_stats.update(patch_stats)
            if patch_prompt.shape == prompt_used.shape:
                aux_stats["patch_spectral_prompt_delta_abs"] = (patch_prompt - prompt_used).abs().mean()

        out, penultimate, intermediate_hidden, adapter_stats = self._forward_model_with_hidden(
            spatial,
            model_fx,
            retrieval_context=retrieval_context,
        )
        self._cached_intermediate_hidden = intermediate_hidden
        self._ensure_finite(
            "forward_model",
            out=out,
            penultimate=penultimate,
            adapter_stats=adapter_stats,
        )
        aux_stats.update(adapter_stats)
        if self.dtchull_full_physics is not None:
            observed_out = project_dtchull_observation(out)
            if self.args.normalize:
                observed_out = self.dataset.y_normalizer.decode(observed_out)
                if y is not None and decode_target:
                    y = self.dataset.y_normalizer.decode(y)
            full_state = build_dtchull_full_state(out, observed_out)
            aux_stats["dtchull_full_state"] = full_state
            aux_stats["dtchull_prompt"] = prompt_used
            out = observed_out
        elif self.nasa_full_physics is not None:
            full_state = build_nasa_full_state(out)
            observed_out = project_nasa_observation(
                full_state,
                cond_for_model,
                gamma=self.args.nasa_full_gamma,
                p_inf=self.args.nasa_full_p_inf,
            )
            if self.args.normalize and y is not None and decode_target:
                y = self.dataset.y_normalizer.decode(y)
            aux_stats["nasa_full_state"] = full_state
            aux_stats["nasa_full_prompt"] = prompt_used
            aux_stats["nasa_full_cond"] = cond_for_model
            if return_stats:
                offsets = parse_float_list(self.args.nasa_full_band_offsets, [0.0, 0.01, 0.02])
                band_pos = build_surface_band_points(pos, offsets)
                band_raw, _, _ = self._forward_aux_raw_state(band_pos, cond_for_model)
                band_state = build_nasa_full_state(band_raw)
                aux_stats["nasa_full_band_pos"] = band_pos
                aux_stats["nasa_full_band_state"] = band_state
            out = observed_out
        elif self.aircraft_full_physics is not None:
            full_state = build_aircraft_full_state(out)
            observed_out = project_aircraft_observation(
                full_state,
                pos,
                mode=self.args.aircraft_full_observation_mode,
            )
            if self.args.normalize and y is not None and decode_target:
                y = self.dataset.y_normalizer.decode(y)
            aux_stats["aircraft_full_state"] = full_state
            aux_stats["aircraft_full_prompt"] = prompt_used
            aux_stats["aircraft_full_cond"] = cond_for_model
            if return_stats:
                offsets = parse_float_list(self.args.aircraft_full_band_offsets, [0.0, 0.01, 0.02])
                band_pos = build_surface_band_points(pos, offsets)
                band_raw, _, _ = self._forward_aux_raw_state(band_pos, cond_for_model)
                band_state = build_aircraft_full_state(band_raw)
                aux_stats["aircraft_full_band_pos"] = band_pos
                aux_stats["aircraft_full_band_state"] = band_state
            out = observed_out
        elif self.crash_full_physics is not None:
            full_state = build_crash_full_state(out, self.args.crash_full_steps)
            observed_out = project_crash_observation(full_state, beta=self.args.crash_full_softmax_beta)
            if self.args.normalize and y is not None and decode_target:
                y = self.dataset.y_normalizer.decode(y)
            aux_stats["crash_full_state"] = full_state
            aux_stats["crash_full_prompt"] = prompt_used
            out = observed_out
        else:
            if self.args.normalize:
                out = self.dataset.y_normalizer.decode(out)
                if y is not None and decode_target:
                    y = self.dataset.y_normalizer.decode(y)
        self._ensure_finite(
            "post_decode",
            out=out,
            y=y,
            aux_stats=aux_stats,
        )
        base_mode = str(getattr(self.args, "intermediate_base_mode", "additive"))
        should_run_base = self.intermediate_base_head is not None and not (
            base_mode == "auxiliary" and not self.intermediate_base_head.training
        )
        if should_run_base:
            base_layer_idx = int(getattr(self.args, "intermediate_base_layer", -1))
            if intermediate_hidden is None or base_layer_idx not in intermediate_hidden:
                raise RuntimeError(
                    "Intermediate base head is enabled but no intermediate hidden state was captured. "
                    "Check intermediate_base_layer or unsupported backbone path."
                )
            case_cond = repeat_case_cond_to_points(cond_for_model, pos.shape[1])
            base_pred = self.intermediate_base_head(
                hidden=intermediate_hidden[base_layer_idx],
                point_feats=frame_pos,
                prompt=prompt_used,
                case_cond=case_cond,
                return_delta=True,
            )
            aux_stats["intermediate_base_pred"] = base_pred
            aux_stats["intermediate_base_l2"] = base_pred.pow(2).mean()
            fused_base = base_pred.detach() if bool(getattr(self.args, "intermediate_base_detach", 1)) else base_pred
            main_pred = out
            aux_stats["intermediate_main_pred"] = main_pred
            if len(self.intermediate_base_head.extra_heads) > 0:
                extra_preds = {}
                for layer_key, extra_head in self.intermediate_base_head.extra_heads.items():
                    layer = int(layer_key)
                    if layer not in intermediate_hidden:
                        raise RuntimeError(f"Missing hidden state for intermediate auxiliary layer {layer}.")
                    extra_preds[layer_key] = extra_head(
                        hidden=intermediate_hidden[layer],
                        point_feats=frame_pos,
                        prompt=prompt_used,
                        case_cond=case_cond,
                        return_delta=True,
                    )
                aux_stats["intermediate_extra_preds"] = extra_preds
            if hasattr(self.intermediate_base_head, "hotspot_head"):
                aux_stats["intermediate_hotspot_pred"] = self.intermediate_base_head.hotspot_head(
                    hidden=intermediate_hidden[base_layer_idx],
                    point_feats=frame_pos,
                    prompt=prompt_used,
                    case_cond=case_cond,
                    return_delta=True,
                )
            if base_mode == "auxiliary":
                aux_stats["intermediate_base_fuse_l2"] = out.new_tensor(0.0)
            elif base_mode in {"additive", "residual"}:
                out = fused_base + main_pred
                aux_stats["intermediate_residual_pred"] = main_pred
                aux_stats["intermediate_base_fuse_l2"] = fused_base.pow(2).mean()
            elif base_mode == "gated_residual":
                case_cond = repeat_case_cond_to_points(cond_for_model, pos.shape[1])
                gate_logits = self.intermediate_base_head.residual_gate(
                    hidden=penultimate,
                    point_feats=frame_pos,
                    prompt=prompt_used,
                    case_cond=case_cond,
                    return_delta=True,
                )
                residual_gate = 1.0 + torch.tanh(gate_logits)
                residual_pred = residual_gate * main_pred
                out = fused_base + residual_pred
                aux_stats["intermediate_residual_pred"] = residual_pred
                aux_stats["intermediate_residual_gate_mean"] = residual_gate.mean()
                aux_stats["intermediate_base_fuse_l2"] = fused_base.pow(2).mean()
            else:
                raise RuntimeError(f"Unsupported intermediate base mode: {base_mode}.")
            self._ensure_finite(
                "intermediate_base_fusion",
                base_pred=base_pred,
                out=out,
                intermediate_base_l2=aux_stats["intermediate_base_l2"],
            )
        if self.output_residual_head is not None:
            case_cond = repeat_case_cond_to_points(cond_for_model, pos.shape[1])
            delta_y = self.output_residual_head(
                hidden=penultimate,
                point_feats=frame_pos,
                prompt=prompt_used,
                case_cond=case_cond,
                return_delta=True,
            )
            out = out + delta_y
            aux_stats["output_residual_l2"] = delta_y.pow(2).mean()
            self._ensure_finite(
                "output_residual",
                delta_y=delta_y,
                out=out,
                output_residual_l2=aux_stats["output_residual_l2"],
            )
        if self._cached_spectral_output_delta is not None:
            out = out + self._cached_spectral_output_delta
            aux_stats["spectral_output_l2"] = self._cached_spectral_output_delta.pow(2).mean()
            self._ensure_finite(
                "spectral_output_residual",
                spectral_output_delta=self._cached_spectral_output_delta,
                out=out,
                spectral_output_l2=aux_stats["spectral_output_l2"],
            )
        if (
            self.patch_spectral_adapter is not None
            and self.patch_spectral_adapter.output_mode == "output_residual"
            and self._cached_patch_spectral_z is not None
        ):
            patch_output_delta, patch_output_gate = self.patch_spectral_adapter.output_residual(
                self._cached_patch_spectral_z,
                hidden=penultimate,
                cond=cond_for_model,
                return_gate=True,
            )
            out = out + patch_output_delta
            aux_stats["patch_spectral_output_l2"] = patch_output_delta.pow(2).mean()
            if patch_output_gate is not None:
                aux_stats["patch_spectral_gate_mean"] = patch_output_gate.mean()
            if getattr(self.patch_spectral_adapter, "_last_output_residual_stats", None):
                aux_stats.update(self.patch_spectral_adapter._last_output_residual_stats)
            self._ensure_finite(
                "patch_spectral_output_residual",
                patch_output_delta=patch_output_delta,
                out=out,
                patch_spectral_output_l2=aux_stats["patch_spectral_output_l2"],
            )
        if self.drivaer_pressure_adapter is not None:
            out, drivaer_adapter_stats = self.drivaer_pressure_adapter(
                frame_pos,
                penultimate,
                out,
            )
            aux_stats.update(drivaer_adapter_stats)
            self._ensure_finite(
                "drivaer_pressure_adapter",
                out=out,
                drivaer_adapter_stats=drivaer_adapter_stats,
            )
        if getattr(self.args, "use_background_field", 0) and not self._use_any_strict_full_physics():
            bg = build_background_field(
                frame_pos,
                prompt_used,
                self.args.dynamics,
                out.shape[-1],
                speed_scale=self.args.background_speed_scale,
            )
            out = out + bg
            aux_stats["background_field_l2"] = bg.pow(2).mean()
        if self.crash_angle_head is not None:
            crash_delta = self.crash_angle_head(
                penultimate,
                cond_for_model,
                return_delta=True,
            )
            out = out + crash_delta
            aux_stats["crash_angle_head_l2"] = crash_delta.pow(2).mean()
        if self.parity_head is not None:
            signed_scalar = extract_signed_condition(cond_for_model, self.args.dynamics)
            parity_delta = self.parity_head(
                penultimate,
                signed_scalar,
                return_delta=True,
            )
            out = out + parity_delta
            aux_stats["parity_head_l2"] = parity_delta.pow(2).mean()
        should_rotate_output = bool(getattr(self.args, "use_condition_frame", 0)) and bool(
            getattr(self.args, "condition_frame_rotate_output", 1)
        )
        if should_rotate_output and not self._use_any_strict_full_physics():
            out = inverse_rotate_output(out, frame_rotation, self.args.dynamics)
        out, hodge_stats = self._maybe_project_output(pos, out, apply_hodge)
        aux_stats.update(hodge_stats)
        should_decode_crash_output = (
            self.args.dynamics == "crash"
            and not decode_target
            and (y is not None or self.light_physics is not None)
        )
        if should_decode_crash_output:
            out = self._decode_crash_target_space(out)
        if return_stats and return_hidden:
            return out, y, aux_stats, penultimate
        if return_stats:
            return out, y, aux_stats
        if return_hidden:
            return out, y, penultimate
        return out, y

    def load_pretrained_with_filter(self, model, pretrained_path, exclude_layers=None, map_location="cpu"):
        if exclude_layers is None:
            exclude_layers = ("mlp2", "ln_3")

        pretrained = torch.load(pretrained_path, map_location=map_location)
        if isinstance(pretrained, dict) and "model" in pretrained:
            pretrained = pretrained["model"]

        model_state = model.state_dict()
        filtered = {
            k: v
            for k, v in pretrained.items()
            if k in model_state
            and model_state[k].shape == v.shape
            and not any(excl in k for excl in exclude_layers)
        }

        model_state.update(filtered)
        model.load_state_dict(model_state)
        print(f"[Pretrain] Loaded {len(filtered)}/{len(pretrained)} parameters")
        return model

    def _save_checkpoint(self):
        if not os.path.exists("./checkpoints"):
            os.makedirs("./checkpoints")
        payload = {"model": self.model.state_dict()}
        if self.learnable_dynamics_prompt is not None:
            payload["learnable_dynamics_prompt"] = self.learnable_dynamics_prompt.state_dict()
        if self.learnable_prompt_fusion is not None:
            payload["learnable_prompt_fusion"] = self.learnable_prompt_fusion.state_dict()
        if self.rff_spectral_branch is not None:
            payload["rff_spectral_branch"] = self.rff_spectral_branch.state_dict()
        if self.patch_spectral_adapter is not None:
            payload["patch_spectral_adapter"] = self.patch_spectral_adapter.state_dict()
        if self.prompt_calibrator is not None:
            payload["prompt_calibrator"] = self.prompt_calibrator.state_dict()
        if self.local_dynamics_nonlocal is not None:
            payload["local_dynamics_nonlocal"] = self.local_dynamics_nonlocal.state_dict()
        if self.prompt_adapter is not None:
            payload["prompt_adapter"] = self.prompt_adapter.state_dict()
        if self.condition_adapter is not None:
            payload["condition_adapter"] = self.condition_adapter.adapter_state_dict()
        if self.output_residual_head is not None:
            payload["output_residual_head"] = self.output_residual_head.state_dict()
        if self.intermediate_base_head is not None:
            payload["intermediate_base_head"] = self.intermediate_base_head.state_dict()
        if self.drivaer_pressure_adapter is not None:
            payload["drivaer_pressure_adapter"] = self.drivaer_pressure_adapter.state_dict()
        if self.crash_angle_head is not None:
            payload["crash_angle_head"] = self.crash_angle_head.state_dict()
        if self.parity_head is not None:
            payload["parity_head"] = self.parity_head.state_dict()
        if self.crash_aligned_prompt is not None:
            payload["crash_aligned_prompt"] = self.crash_aligned_prompt.state_dict()
        torch.save(payload, os.path.join("./checkpoints", self.args.save_name + ".pt"))

    def _checkpoint_name(self):
        load_name = getattr(self.args, "load_name", "")
        return load_name if load_name else self.args.save_name

    def _resolve_checkpoint_path(self, name: str) -> str:
        candidates = []
        if os.path.isabs(name):
            candidates.append(name)
        else:
            candidates.append(name)
            candidates.append(os.path.join("./checkpoints", name))
        if not name.endswith(".pt"):
            if os.path.isabs(name):
                candidates.append(name + ".pt")
            else:
                candidates.append(os.path.join("./checkpoints", name + ".pt"))
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return candidates[-1]

    def _load_checkpoint_from_name(self, name: str):
        state = torch.load(self._resolve_checkpoint_path(name))
        if isinstance(state, dict) and "model" in state:
            self.model.load_state_dict(state["model"])
            if self.learnable_dynamics_prompt is not None and "learnable_dynamics_prompt" in state:
                self.learnable_dynamics_prompt.load_state_dict(state["learnable_dynamics_prompt"])
            if self.learnable_prompt_fusion is not None and "learnable_prompt_fusion" in state:
                self.learnable_prompt_fusion.load_state_dict(state["learnable_prompt_fusion"])
            if self.rff_spectral_branch is not None and "rff_spectral_branch" in state:
                self.rff_spectral_branch.load_state_dict(state["rff_spectral_branch"])
            if self.patch_spectral_adapter is not None and "patch_spectral_adapter" in state:
                self.patch_spectral_adapter.load_state_dict(state["patch_spectral_adapter"])
            if self.prompt_calibrator is not None and "prompt_calibrator" in state:
                self.prompt_calibrator.load_state_dict(state["prompt_calibrator"])
            if self.local_dynamics_nonlocal is not None and "local_dynamics_nonlocal" in state:
                self.local_dynamics_nonlocal.load_state_dict(state["local_dynamics_nonlocal"])
            if self.prompt_adapter is not None and "prompt_adapter" in state:
                self.prompt_adapter.load_state_dict(state["prompt_adapter"])
            if self.condition_adapter is not None and "condition_adapter" in state:
                self.condition_adapter.load_adapter_state_dict(state["condition_adapter"])
            if self.output_residual_head is not None and "output_residual_head" in state:
                self.output_residual_head.load_state_dict(state["output_residual_head"])
            if self.intermediate_base_head is not None and "intermediate_base_head" in state:
                self.intermediate_base_head.load_state_dict(state["intermediate_base_head"])
            if self.drivaer_pressure_adapter is not None and "drivaer_pressure_adapter" in state:
                self.drivaer_pressure_adapter.load_state_dict(state["drivaer_pressure_adapter"])
            if self.crash_angle_head is not None and "crash_angle_head" in state:
                self.crash_angle_head.load_state_dict(state["crash_angle_head"])
            if self.parity_head is not None and "parity_head" in state:
                self.parity_head.load_state_dict(state["parity_head"])
            if self.crash_aligned_prompt is not None and "crash_aligned_prompt" in state:
                self.crash_aligned_prompt.load_state_dict(state["crash_aligned_prompt"])
        else:
            self.model.load_state_dict(state)
        self.retrieval_index = None

    def _load_checkpoint(self):
        self._load_checkpoint_from_name(self._checkpoint_name())

    def vali(self):
        myloss = L2Loss(size_average=False)
        self.model.eval()
        if self.learnable_dynamics_prompt is not None:
            self.learnable_dynamics_prompt.eval()
        if self.learnable_prompt_fusion is not None:
            self.learnable_prompt_fusion.eval()
        if self.patch_spectral_adapter is not None:
            self.patch_spectral_adapter.eval()
        if self.crash_aligned_prompt is not None:
            self.crash_aligned_prompt.eval()
        if self.prompt_adapter is not None:
            self.prompt_adapter.eval()
        if self.prompt_calibrator is not None:
            self.prompt_calibrator.eval()
        if self.local_dynamics_nonlocal is not None:
            self.local_dynamics_nonlocal.eval()
        if self.condition_adapter is not None:
            self.condition_adapter.eval()
        if self.output_residual_head is not None:
            self.output_residual_head.eval()
        if self.intermediate_base_head is not None:
            self.intermediate_base_head.eval()
        if self.drivaer_pressure_adapter is not None:
            self.drivaer_pressure_adapter.eval()
        if self.crash_angle_head is not None:
            self.crash_angle_head.eval()
        if self.parity_head is not None:
            self.parity_head.eval()
        if self.hodge_projector is not None:
            self.hodge_projector.eval()
        if self.weak_form is not None:
            self.weak_form.eval()
        if self.dtchull_physics is not None:
            self.dtchull_physics.eval()
        if self.light_physics is not None:
            self.light_physics.eval()
        if self.dtchull_full_physics is not None:
            self.dtchull_full_physics.eval()
        if self.nasa_full_physics is not None:
            self.nasa_full_physics.eval()
        if self.aircraft_full_physics is not None:
            self.aircraft_full_physics.eval()
        if self.crash_full_physics is not None:
            self.crash_full_physics.eval()
        if self.condition_consistency is not None:
            self.condition_consistency.eval()
        self._ensure_retrieval_index()
        rel_err = 0.0
        with torch.no_grad():
            for pos, fx, cond, y in self.test_loader:
                pos, fx, cond, y = pos.cuda(), fx.cuda(), cond.cuda(), y.cuda()
                out, y = self._forward_batch(
                    pos,
                    fx,
                    cond,
                    y=y,
                    apply_hodge=self._should_apply_hodge("eval"),
                )
                rel_err += myloss(out, y).item()

        rel_err /= self.args.ntest
        return rel_err

    def _drivaer_split_supervised_loss(self, out, y, pos):
        batch = out.shape[0]
        eps = 1e-8
        pressure_loss = torch.norm(
            (out[:, :, :1] - y[:, :, :1]).reshape(batch, -1),
            p=2,
            dim=1,
        ) / torch.norm(y[:, :, :1].reshape(batch, -1), p=2, dim=1).clamp_min(eps)
        pressure_loss = pressure_loss.sum()

        volume_mask = (pos[:, :, 3:4].abs() > float(self.args.drivaer_split_surface_eps)).to(dtype=out.dtype)
        surface_mask = 1.0 - volume_mask
        surface_pressure_diff = (out[:, :, :1] - y[:, :, :1]) * surface_mask
        surface_pressure_target = y[:, :, :1] * surface_mask
        surface_pressure_loss = torch.norm(surface_pressure_diff.reshape(batch, -1), p=2, dim=1) / torch.norm(
            surface_pressure_target.reshape(batch, -1),
            p=2,
            dim=1,
        ).clamp_min(eps)
        surface_pressure_loss = surface_pressure_loss.sum()

        volume_pressure_diff = (out[:, :, :1] - y[:, :, :1]) * volume_mask
        volume_pressure_target = y[:, :, :1] * volume_mask
        volume_pressure_loss = torch.norm(volume_pressure_diff.reshape(batch, -1), p=2, dim=1) / torch.norm(
            volume_pressure_target.reshape(batch, -1),
            p=2,
            dim=1,
        ).clamp_min(eps)
        volume_pressure_loss = volume_pressure_loss.sum()

        vel_diff = (out[:, :, 1:4] - y[:, :, 1:4]) * volume_mask
        vel_target = y[:, :, 1:4] * volume_mask
        velocity_loss = torch.norm(vel_diff.reshape(batch, -1), p=2, dim=1) / torch.norm(
            vel_target.reshape(batch, -1),
            p=2,
            dim=1,
        ).clamp_min(eps)
        velocity_loss = velocity_loss.sum()

        x_norm = (pos[:, :, 0:1] + 3.0) / 7.2
        wake_mask = volume_mask * (x_norm > float(getattr(self.args, "drivaer_wake_x_norm_threshold", 0.6))).to(
            dtype=out.dtype
        )
        wake_diff = (out[:, :, 1:4] - y[:, :, 1:4]) * wake_mask
        wake_target = y[:, :, 1:4] * wake_mask
        wake_loss = torch.norm(wake_diff.reshape(batch, -1), p=2, dim=1) / torch.norm(
            wake_target.reshape(batch, -1),
            p=2,
            dim=1,
        ).clamp_min(eps)
        wake_loss = wake_loss.sum()

        total = (
            float(self.args.drivaer_pressure_loss_weight) * pressure_loss
            + float(getattr(self.args, "drivaer_surface_pressure_loss_weight", 0.0)) * surface_pressure_loss
            + float(getattr(self.args, "drivaer_volume_pressure_loss_weight", 0.0)) * volume_pressure_loss
            + float(self.args.drivaer_velocity_loss_weight) * velocity_loss
            + float(getattr(self.args, "drivaer_wake_loss_weight", 0.0)) * wake_loss
        )
        return total, pressure_loss.detach(), velocity_loss.detach(), wake_loss.detach()

    def train(self):
        init_ckpt = getattr(self.args, "init_checkpoint_name", "")
        if init_ckpt:
            self._load_checkpoint_from_name(init_ckpt)
        elif self.args.finetune:
            self.model = self.load_pretrained_with_filter(
                self.model, "./checkpoints/" + self.args.finetune_name + ".pt"
            )
        self.retrieval_index = None
        self._ensure_retrieval_index()

        optimizer_param_groups = self._optimizer_param_groups()
        trainable_params = []
        for group in optimizer_param_groups:
            trainable_params.extend(group["params"])

        if self.args.optimizer == "AdamW":
            optimizer = torch.optim.AdamW(optimizer_param_groups, lr=self.args.lr, weight_decay=self.args.weight_decay)
        elif self.args.optimizer == "Adam":
            optimizer = torch.optim.Adam(optimizer_param_groups, lr=self.args.lr, weight_decay=self.args.weight_decay)
        else:
            raise ValueError("Optimizer only AdamW or Adam")

        if self.args.scheduler == "OneCycleLR":
            max_lrs = [group.get("lr", self.args.lr) for group in optimizer.param_groups]
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=max_lrs,
                epochs=self.args.epochs,
                steps_per_epoch=len(self.train_loader),
                pct_start=self.args.pct_start,
            )
        elif self.args.scheduler == "CosineAnnealingLR":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epochs)
        elif self.args.scheduler == "StepLR":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=self.args.step_size, gamma=self.args.gamma
            )
        else:
            raise ValueError("Unknown scheduler")

        myloss = L2Loss(size_average=False)
        train_loss_list = []
        test_loss_list = []

        for ep in range(self.args.epochs):
            if hasattr(self.train_loader.dataset, "set_epoch"):
                self.train_loader.dataset.set_epoch(ep)
            spectral_only_active = self._set_rff_spectral_stage()
            patch_spectral_only_active = False
            if not spectral_only_active:
                patch_spectral_only_active = self._set_patch_spectral_stage()
            crash_head_only_active = False
            if not spectral_only_active and not patch_spectral_only_active:
                crash_head_only_active = self._set_crash_aligned_prompt_stage(ep)
            if not spectral_only_active and not patch_spectral_only_active and not crash_head_only_active:
                self._restore_default_trainability()
                self._set_condition_adapter_stage(ep)
            self.model.train()
            if self.learnable_dynamics_prompt is not None:
                self.learnable_dynamics_prompt.train()
            if self.learnable_prompt_fusion is not None:
                self.learnable_prompt_fusion.train()
            if self.rff_spectral_branch is not None:
                self.rff_spectral_branch.train()
            if self.patch_spectral_adapter is not None:
                self.patch_spectral_adapter.train()
            if self.crash_aligned_prompt is not None:
                self.crash_aligned_prompt.train()
            if self.local_dynamics_nonlocal is not None:
                self.local_dynamics_nonlocal.train()
            if self.prompt_calibrator is not None:
                self.prompt_calibrator.train()
            if self.prompt_adapter is not None:
                self.prompt_adapter.train()
            if self.condition_adapter is not None:
                self.condition_adapter.train()
            if self.output_residual_head is not None:
                self.output_residual_head.train()
            if self.intermediate_base_head is not None:
                self.intermediate_base_head.train()
            if self.drivaer_pressure_adapter is not None:
                self.drivaer_pressure_adapter.train()
            if self.crash_angle_head is not None:
                self.crash_angle_head.train()
            if self.parity_head is not None:
                self.parity_head.train()
            if self.hodge_projector is not None:
                self.hodge_projector.train()
            if self.weak_form is not None:
                self.weak_form.train()
            if self.dtchull_physics is not None:
                self.dtchull_physics.train()
            if self.light_physics is not None:
                self.light_physics.train()
            if self.dtchull_full_physics is not None:
                self.dtchull_full_physics.train()
            if self.nasa_full_physics is not None:
                self.nasa_full_physics.train()
            if self.aircraft_full_physics is not None:
                self.aircraft_full_physics.train()
            if self.crash_full_physics is not None:
                self.crash_full_physics.train()
            if self.condition_consistency is not None:
                self.condition_consistency.train()
            train_loss = 0.0
            sup_loss_meter = 0.0
            weak_cont_meter = 0.0
            weak_mom_meter = 0.0
            dtchull_wall_meter = 0.0
            dtchull_global_meter = 0.0
            dtchull_flux_meter = 0.0
            dtchull_phys_meter = 0.0
            light_phys_pde_meter = 0.0
            light_phys_bc_meter = 0.0
            light_phys_glob_meter = 0.0
            light_phys_points_meter = 0.0
            dtc_full_cont_meter = 0.0
            dtc_full_alpha_meter = 0.0
            dtc_full_mom_meter = 0.0
            dtc_full_kw_meter = 0.0
            dtc_full_bc_meter = 0.0
            dtc_full_ff_meter = 0.0
            dtc_full_fs_meter = 0.0
            dtc_full_total_meter = 0.0
            nasa_full_cont_meter = 0.0
            nasa_full_mom_meter = 0.0
            nasa_full_energy_meter = 0.0
            nasa_full_eos_meter = 0.0
            nasa_full_wall_meter = 0.0
            nasa_full_ff_meter = 0.0
            nasa_full_entropy_meter = 0.0
            nasa_full_total_meter = 0.0
            aircraft_full_cont_meter = 0.0
            aircraft_full_mom_meter = 0.0
            aircraft_full_energy_meter = 0.0
            aircraft_full_eos_meter = 0.0
            aircraft_full_wall_meter = 0.0
            aircraft_full_ff_meter = 0.0
            aircraft_full_total_meter = 0.0
            crash_full_kin_meter = 0.0
            crash_full_mom_meter = 0.0
            crash_full_const_meter = 0.0
            crash_full_init_meter = 0.0
            crash_full_contact_meter = 0.0
            crash_full_total_meter = 0.0
            adapter_reg_meter = 0.0
            spectral_reg_meter = 0.0
            spectral_output_meter = 0.0
            patch_spectral_reg_meter = 0.0
            patch_spectral_fusion_meter = 0.0
            patch_spectral_z_meter = 0.0
            patch_spectral_output_meter = 0.0
            patch_spectral_gate_meter = 0.0
            local_dynamics_delta_meter = 0.0
            local_dynamics_shift_meter = 0.0
            output_residual_meter = 0.0
            intermediate_base_sup_meter = 0.0
            intermediate_base_fuse_meter = 0.0
            intermediate_extra_sup_meter = 0.0
            intermediate_hotspot_sup_meter = 0.0
            drivaer_adapter_reg_meter = 0.0
            drivaer_adapter_delta_meter = 0.0
            drivaer_adapter_surface_delta_meter = 0.0
            drivaer_adapter_volume_delta_meter = 0.0
            crash_angle_head_meter = 0.0
            parity_head_meter = 0.0
            crash_aux_hotspot_meter = 0.0
            crash_aux_nonneg_meter = 0.0
            crash_aux_total_meter = 0.0
            crash_hotspot_ratio_meter = 0.0
            crash_residual_ohem_meter = 0.0
            crash_soft_ohem_meter = 0.0
            crash_frequency_loss_meter = 0.0
            condition_consistency_meter = 0.0
            condition_perturb_meter = 0.0
            direction_aux_meter = 0.0
            drivaer_pressure_loss_meter = 0.0
            drivaer_velocity_loss_meter = 0.0
            drivaer_wake_loss_meter = 0.0
            intermediate_aux_factor = self._intermediate_aux_factor(ep)

            for pos, fx, cond, y in self.train_loader:
                pos, fx, cond, y = pos.cuda(), fx.cuda(), cond.cuda(), y.cuda()
                out, y, aux_stats, penultimate = self._forward_batch(
                    pos,
                    fx,
                    cond,
                    y=y,
                    decode_target=True,
                    apply_hodge=self._should_apply_hodge("train"),
                    return_stats=True,
                    return_hidden=True,
                )
                if getattr(self.args, "use_drivaer_mixed_loss", 0) and self.args.dynamics == "drivAerml":
                    full_loss = myloss(out, y)
                    split_loss, pressure_loss, velocity_loss, wake_loss = self._drivaer_split_supervised_loss(out, y, pos)
                    sup_loss = float(getattr(self.args, "drivaer_full_loss_weight", 1.0)) * full_loss + split_loss
                    drivaer_pressure_loss_meter += pressure_loss.item()
                    drivaer_velocity_loss_meter += velocity_loss.item()
                    drivaer_wake_loss_meter += wake_loss.item()
                elif getattr(self.args, "use_drivaer_split_loss", 0) and self.args.dynamics == "drivAerml":
                    sup_loss, pressure_loss, velocity_loss, wake_loss = self._drivaer_split_supervised_loss(out, y, pos)
                    drivaer_pressure_loss_meter += pressure_loss.item()
                    drivaer_velocity_loss_meter += velocity_loss.item()
                    drivaer_wake_loss_meter += wake_loss.item()
                else:
                    sup_loss = myloss(out, y)
                self._ensure_finite(
                    "train_step_before_loss_merge",
                    out=out,
                    y=y,
                    prompt_used=self._cached_prompt_used,
                    prompt_delta=getattr(self, "_cached_prompt_delta", None),
                    cond_feats=self._cached_cond_feats,
                    sup_loss=sup_loss,
                )
                loss = sup_loss
                sup_loss_meter += sup_loss.item()
                has_intermediate_aux = self.intermediate_base_head is not None and any(
                    weight > 0
                    for weight in [
                        float(getattr(self.args, "lambda_intermediate_base", 0.0)),
                        float(getattr(self.args, "lambda_intermediate_residual", 0.0)),
                        float(getattr(self.args, "intermediate_base_extra_weight", 0.0)),
                        float(getattr(self.args, "lambda_intermediate_hotspot", 0.0)),
                    ]
                )
                if has_intermediate_aux:
                    base_pred = aux_stats.get("intermediate_base_pred", None)
                    if base_pred is None:
                        raise RuntimeError("Intermediate base head is enabled but intermediate_base_pred is missing.")
                    target_cache = {"label": y}

                    def resolve_aux_target(target_mode):
                        if target_mode not in target_cache:
                            if target_mode != "knn_smooth":
                                raise RuntimeError(f"Unsupported intermediate auxiliary target: {target_mode}.")
                            target_cache[target_mode] = self.patch_spectral_adapter.smooth_point_values(y)
                        return target_cache[target_mode]

                    base_target = resolve_aux_target(
                        str(getattr(self.args, "intermediate_base_target", "label"))
                    )
                    base_weight = float(getattr(self.args, "lambda_intermediate_base", 0.0))
                    if base_weight > 0:
                        base_sup_loss = myloss(base_pred, base_target)
                        loss = loss + intermediate_aux_factor * base_weight * base_sup_loss
                        intermediate_base_sup_meter += base_sup_loss.item()
                    intermediate_base_fuse_meter += aux_stats.get("intermediate_base_fuse_l2", out.new_tensor(0.0)).item()
                    residual_weight = float(getattr(self.args, "lambda_intermediate_residual", 0.0))
                    if residual_weight > 0:
                        residual_pred = aux_stats.get("intermediate_residual_pred", None)
                        if residual_pred is None:
                            raise RuntimeError(
                                "Intermediate residual supervision requires mode='residual' or 'gated_residual'."
                            )
                        residual_target = y - base_target
                        residual_sup_loss = myloss(residual_pred, residual_target)
                        loss = loss + intermediate_aux_factor * residual_weight * residual_sup_loss
                    extra_weight = float(getattr(self.args, "intermediate_base_extra_weight", 0.0))
                    extra_preds = aux_stats.get("intermediate_extra_preds", {})
                    if extra_weight > 0:
                        if not extra_preds:
                            raise RuntimeError("Additional intermediate auxiliary weight requires extra heads.")
                        extra_target = resolve_aux_target(
                            str(getattr(self.args, "intermediate_base_extra_target", "label"))
                        )
                        per_head_weight = extra_weight / len(extra_preds)
                        for extra_pred in extra_preds.values():
                            extra_sup_loss = myloss(extra_pred, extra_target)
                            loss = loss + intermediate_aux_factor * per_head_weight * extra_sup_loss
                            intermediate_extra_sup_meter += extra_sup_loss.item() / len(extra_preds)
                    hotspot_weight = float(getattr(self.args, "lambda_intermediate_hotspot", 0.0))
                    if hotspot_weight > 0:
                        hotspot_pred = aux_stats.get("intermediate_hotspot_pred", None)
                        if hotspot_pred is None:
                            raise RuntimeError("Hotspot auxiliary weight requires use_intermediate_hotspot_aux=1.")
                        hotspot_target = y - resolve_aux_target("knn_smooth")
                        hotspot_sup_loss = myloss(hotspot_pred, hotspot_target)
                        loss = loss + intermediate_aux_factor * hotspot_weight * hotspot_sup_loss
                        intermediate_hotspot_sup_meter += hotspot_sup_loss.item()
                if bool(getattr(self.args, "use_crash_residual_ohem", 0)) and self.args.dynamics == "crash":
                    ohem_start = max(0, int(getattr(self.args, "crash_residual_ohem_start_epoch", 50)))
                    ohem_weight = float(getattr(self.args, "crash_residual_ohem_weight", 0.0))
                    if ep >= ohem_start and ohem_weight > 0:
                        ratio = float(getattr(self.args, "crash_residual_ohem_ratio", 0.2))
                        if not 0.0 < ratio <= 1.0:
                            raise ValueError("crash_residual_ohem_ratio must be in (0, 1].")
                        point_error = (out - y).pow(2).mean(dim=-1)
                        hard_count = max(1, min(point_error.shape[1], int(round(ratio * point_error.shape[1]))))
                        hard_indices = torch.topk(
                            point_error.detach(),
                            k=hard_count,
                            dim=1,
                            largest=True,
                            sorted=False,
                        ).indices
                        gather_indices = hard_indices.unsqueeze(-1).expand(-1, -1, out.shape[-1])
                        hard_out = torch.gather(out, dim=1, index=gather_indices)
                        hard_y = torch.gather(y, dim=1, index=gather_indices)
                        hard_loss = myloss(hard_out, hard_y)
                        ramp_epochs = max(1, int(getattr(self.args, "crash_residual_ohem_ramp_epochs", 20)))
                        ohem_factor = min(1.0, float(ep - ohem_start + 1) / float(ramp_epochs))
                        loss = loss + ohem_factor * ohem_weight * hard_loss
                        crash_residual_ohem_meter += hard_loss.item()
                if bool(getattr(self.args, "use_crash_soft_ohem", 0)) and self.args.dynamics == "crash":
                    if bool(getattr(self.args, "use_crash_residual_ohem", 0)):
                        raise ValueError("Hard and soft crash OHEM cannot be enabled together.")
                    soft_start = max(0, int(getattr(self.args, "crash_residual_ohem_start_epoch", 50)))
                    soft_weight = float(getattr(self.args, "crash_soft_ohem_weight", 0.0))
                    if ep >= soft_start and soft_weight > 0:
                        residual = (out - y).pow(2).mean(dim=-1).sqrt().detach()
                        power = float(getattr(self.args, "crash_soft_ohem_power", 1.5))
                        max_weight = float(getattr(self.args, "crash_soft_ohem_max_weight", 5.0))
                        normalized = residual / residual.mean(dim=1, keepdim=True).clamp_min(1e-8)
                        point_weights = (1.0 + normalized.clamp_min(0.0).pow(power)).clamp_max(max_weight)
                        point_weights = point_weights / point_weights.mean(dim=1, keepdim=True)
                        weighted_diff = point_weights.unsqueeze(-1) * (out - y).pow(2)
                        weighted_target = point_weights.unsqueeze(-1) * y.pow(2)
                        soft_loss = weighted_diff.sum(dim=(1, 2)).sqrt() / weighted_target.sum(
                            dim=(1, 2)
                        ).sqrt().clamp_min(1e-8)
                        soft_loss = soft_loss.sum()
                        ramp_epochs = max(1, int(getattr(self.args, "crash_residual_ohem_ramp_epochs", 20)))
                        soft_factor = min(1.0, float(ep - soft_start + 1) / float(ramp_epochs))
                        loss = loss + soft_factor * soft_weight * soft_loss
                        crash_soft_ohem_meter += soft_loss.item()
                if bool(getattr(self.args, "use_crash_frequency_loss", 0)) and self.args.dynamics == "crash":
                    frequency_start = max(0, int(getattr(self.args, "crash_frequency_loss_start_epoch", 50)))
                    frequency_weight = float(getattr(self.args, "crash_frequency_loss_weight", 0.0))
                    if ep >= frequency_start and frequency_weight > 0:
                        frequency_loss = self._crash_frequency_output_loss(out, y)
                        ramp_epochs = max(1, int(getattr(self.args, "crash_frequency_loss_ramp_epochs", 20)))
                        frequency_factor = min(
                            1.0,
                            float(ep - frequency_start + 1) / float(ramp_epochs),
                        )
                        loss = loss + frequency_factor * frequency_weight * frequency_loss
                        crash_frequency_loss_meter += frequency_loss.item()
                if getattr(self.args, "use_direction_aux_loss", 0):
                    direction_aux = compute_direction_aux_loss(
                        self.args.dynamics,
                        self._cached_prompt_used,
                        y,
                    )
                    if direction_aux is not None:
                        aux_weight = float(getattr(self.args, "direction_aux_weight", -1.0))
                        if aux_weight < 0:
                            aux_weight = default_direction_aux_weight(self.args.dynamics)
                        if aux_weight > 0:
                            loss = loss + aux_weight * direction_aux
                            direction_aux_meter += direction_aux.item()
                            self._ensure_finite(
                                "direction_aux_loss",
                                direction_aux=direction_aux,
                                total_loss=loss,
                            )
                if self._should_apply_hodge("train") and self.args.hodge_div_penalty > 0:
                    loss = loss + self.args.hodge_div_penalty * aux_stats["proj_div_l2"]
                if self.condition_adapter is not None and self.args.lambda_adapter > 0:
                    loss = loss + self.args.lambda_adapter * aux_stats["adapter_reg"]
                    adapter_reg_meter += aux_stats["adapter_reg"].item()
                if self.rff_spectral_branch is not None:
                    spectral_reg_meter += aux_stats.get("spectral_reg", out.new_tensor(0.0)).item()
                    if self.args.lambda_rff_spectral > 0:
                        loss = loss + self.args.lambda_rff_spectral * aux_stats["spectral_reg"]
                    if "spectral_output_l2" in aux_stats:
                        spectral_output_meter += aux_stats["spectral_output_l2"].item()
                if self.patch_spectral_adapter is not None:
                    patch_spectral_reg_meter += aux_stats.get("patch_spectral_reg", out.new_tensor(0.0)).item()
                    patch_spectral_fusion_meter += aux_stats.get("patch_spectral_fusion_l2", out.new_tensor(0.0)).item()
                    patch_spectral_z_meter += aux_stats.get("patch_spectral_z_norm", out.new_tensor(0.0)).item()
                    patch_spectral_output_meter += aux_stats.get("patch_spectral_output_l2", out.new_tensor(0.0)).item()
                    patch_spectral_gate_meter += aux_stats.get("patch_spectral_gate_mean", out.new_tensor(0.0)).item()
                    if self.args.lambda_patch_spectral > 0:
                        loss = loss + self.args.lambda_patch_spectral * aux_stats["patch_spectral_reg"]
                if "local_dynamics_delta_cond_l2" in aux_stats:
                    local_dynamics_delta_meter += aux_stats["local_dynamics_delta_cond_l2"].item()
                if "local_dynamics_prompt_shift_l2" in aux_stats:
                    local_dynamics_shift_meter += aux_stats["local_dynamics_prompt_shift_l2"].item()
                if self.output_residual_head is not None and self.args.lambda_output_residual > 0:
                    loss = loss + self.args.lambda_output_residual * aux_stats["output_residual_l2"]
                    output_residual_meter += aux_stats["output_residual_l2"].item()
                if self.drivaer_pressure_adapter is not None:
                    drivaer_adapter_reg = aux_stats.get("drivaer_pressure_adapter_reg", out.new_tensor(0.0))
                    drivaer_adapter_reg_meter += drivaer_adapter_reg.item()
                    drivaer_adapter_delta_meter += aux_stats.get(
                        "drivaer_pressure_adapter_delta_l2",
                        out.new_tensor(0.0),
                    ).item()
                    drivaer_adapter_surface_delta_meter += aux_stats.get(
                        "drivaer_pressure_adapter_surface_delta_l2",
                        out.new_tensor(0.0),
                    ).item()
                    drivaer_adapter_volume_delta_meter += aux_stats.get(
                        "drivaer_pressure_adapter_volume_delta_l2",
                        out.new_tensor(0.0),
                    ).item()
                    if self.args.lambda_drivaer_pressure_adapter > 0:
                        loss = loss + self.args.lambda_drivaer_pressure_adapter * drivaer_adapter_reg
                if self.crash_angle_head is not None:
                    crash_angle_head_meter += aux_stats["crash_angle_head_l2"].item()
                if self.parity_head is not None:
                    parity_head_meter += aux_stats["parity_head_l2"].item()
                if self.weak_form is not None:
                    if self.args.weak_form_mode == "continuity_momentum":
                        warmup = max(0, int(getattr(self.args, "weak_form_momentum_warmup", 0)))
                        momentum_factor = 1.0 if warmup <= 0 else min(1.0, float(ep + 1) / float(warmup))
                    else:
                        momentum_factor = 0.0
                    weak_loss, weak_stats = self.weak_form(pos, out, momentum_factor=momentum_factor)
                    loss = loss + self.args.weak_form_weight * weak_loss
                    weak_cont_meter += weak_stats["weak_continuity"].item()
                    weak_mom_meter += weak_stats["weak_momentum"].item()
                if self.dtchull_physics is not None:
                    warmup = max(0, int(getattr(self.args, "dtchull_physics_warmup", 0)))
                    physics_factor = 1.0 if warmup <= 0 else min(1.0, float(ep + 1) / float(warmup))
                    physics_loss, physics_stats = self.dtchull_physics(pos, out, y)
                    loss = loss + physics_factor * physics_loss
                    dtchull_wall_meter += physics_stats["dtchull_wall_bc"].item()
                    dtchull_global_meter += physics_stats["dtchull_global_proxy"].item()
                    dtchull_flux_meter += physics_stats["dtchull_wall_flux"].item()
                    dtchull_phys_meter += physics_stats["dtchull_phys_total"].item()
                if self.light_physics is not None:
                    light_terms = self._compute_light_physics_terms(
                        pos=pos,
                        fx=fx,
                        cond=cond,
                        out=out,
                        y=y,
                        penultimate=penultimate,
                        prompt=self._cached_prompt_used,
                    )
                    weights = self._light_physics_weights()
                    lambda_phys = self._light_physics_lambda(ep)
                    physics_loss = (
                        weights["pde"] * light_terms["pde"]
                        + weights["bc"] * light_terms["bc"]
                        + weights["glob"] * light_terms["glob"]
                    )
                    loss = loss + lambda_phys * physics_loss
                    light_phys_pde_meter += light_terms["pde"].item()
                    light_phys_bc_meter += light_terms["bc"].item()
                    light_phys_glob_meter += light_terms["glob"].item()
                    light_phys_points_meter += light_terms["sampled_points"].item()
                if self.dtchull_full_physics is not None:
                    warmup = max(0, int(getattr(self.args, "dtchull_full_physics_warmup", 0)))
                    physics_factor = 1.0 if warmup <= 0 else min(1.0, float(ep + 1) / float(warmup))
                    physics_loss, physics_stats = self.dtchull_full_physics(
                        pos,
                        aux_stats["dtchull_full_state"],
                        aux_stats["dtchull_prompt"],
                    )
                    loss = loss + physics_factor * physics_loss
                    dtc_full_cont_meter += physics_stats["dtc_full_continuity"].item()
                    dtc_full_alpha_meter += physics_stats["dtc_full_alpha_transport"].item()
                    dtc_full_mom_meter += physics_stats["dtc_full_momentum"].item()
                    dtc_full_kw_meter += physics_stats["dtc_full_komega"].item()
                    dtc_full_bc_meter += physics_stats["dtc_full_bc"].item()
                    dtc_full_ff_meter += physics_stats["dtc_full_farfield"].item()
                    dtc_full_fs_meter += physics_stats["dtc_full_freesurface"].item()
                    dtc_full_total_meter += physics_stats["dtc_full_total"].item()
                if self.nasa_full_physics is not None:
                    warmup = max(0, int(getattr(self.args, "nasa_full_physics_warmup", 0)))
                    physics_factor = 1.0 if warmup <= 0 else min(1.0, float(ep + 1) / float(warmup))
                    physics_loss, physics_stats = self.nasa_full_physics(
                        pos,
                        aux_stats["nasa_full_state"],
                        aux_stats["nasa_full_band_pos"],
                        aux_stats["nasa_full_band_state"],
                        aux_stats["nasa_full_cond"],
                    )
                    loss = loss + physics_factor * physics_loss
                    nasa_full_cont_meter += physics_stats["nasa_full_continuity"].item()
                    nasa_full_mom_meter += physics_stats["nasa_full_momentum"].item()
                    nasa_full_energy_meter += physics_stats["nasa_full_energy"].item()
                    nasa_full_eos_meter += physics_stats["nasa_full_eos"].item()
                    nasa_full_wall_meter += physics_stats["nasa_full_wall"].item()
                    nasa_full_ff_meter += physics_stats["nasa_full_farfield"].item()
                    nasa_full_entropy_meter += physics_stats["nasa_full_entropy"].item()
                    nasa_full_total_meter += physics_stats["nasa_full_total"].item()
                if self.aircraft_full_physics is not None:
                    warmup = max(0, int(getattr(self.args, "aircraft_full_physics_warmup", 0)))
                    physics_factor = 1.0 if warmup <= 0 else min(1.0, float(ep + 1) / float(warmup))
                    physics_loss, physics_stats = self.aircraft_full_physics(
                        pos,
                        aux_stats["aircraft_full_state"],
                        aux_stats["aircraft_full_band_pos"],
                        aux_stats["aircraft_full_band_state"],
                        aux_stats["aircraft_full_cond"],
                    )
                    loss = loss + physics_factor * physics_loss
                    aircraft_full_cont_meter += physics_stats["aircraft_full_continuity"].item()
                    aircraft_full_mom_meter += physics_stats["aircraft_full_momentum"].item()
                    aircraft_full_energy_meter += physics_stats["aircraft_full_energy"].item()
                    aircraft_full_eos_meter += physics_stats["aircraft_full_eos"].item()
                    aircraft_full_wall_meter += physics_stats["aircraft_full_wall"].item()
                    aircraft_full_ff_meter += physics_stats["aircraft_full_farfield"].item()
                    aircraft_full_total_meter += physics_stats["aircraft_full_total"].item()
                if self.crash_full_physics is not None:
                    warmup = max(0, int(getattr(self.args, "crash_full_physics_warmup", 0)))
                    physics_factor = 1.0 if warmup <= 0 else min(1.0, float(ep + 1) / float(warmup))
                    physics_loss, physics_stats = self.crash_full_physics(
                        pos,
                        aux_stats["crash_full_state"],
                        aux_stats["crash_full_prompt"],
                    )
                    loss = loss + physics_factor * physics_loss
                    crash_full_kin_meter += physics_stats["crash_full_kinematic"].item()
                    crash_full_mom_meter += physics_stats["crash_full_momentum"].item()
                    crash_full_const_meter += physics_stats["crash_full_constitutive"].item()
                    crash_full_init_meter += physics_stats["crash_full_init"].item()
                    crash_full_contact_meter += physics_stats["crash_full_contact"].item()
                    crash_full_total_meter += physics_stats["crash_full_total"].item()
                if self.crash_aux_regularizer is not None:
                    crash_out = self._decode_crash_target_space(out)
                    crash_y = self._decode_crash_target_space(y)
                    crash_aux_loss, crash_aux_stats = self.crash_aux_regularizer(crash_out, crash_y)
                    warmup = max(0, int(getattr(self.args, "crash_aux_warmup", 0)))
                    aux_factor = 1.0 if warmup <= 0 else min(1.0, float(ep + 1) / float(warmup))
                    loss = loss + aux_factor * crash_aux_loss
                    crash_aux_hotspot_meter += crash_aux_stats["crash_hotspot_loss"].item()
                    crash_aux_nonneg_meter += crash_aux_stats["crash_nonneg_loss"].item()
                    crash_aux_total_meter += (aux_factor * crash_aux_stats["crash_aux_total"]).item()
                    crash_hotspot_ratio_meter += crash_aux_stats["crash_hotspot_ratio"].item()
                if self.condition_consistency is not None and self.args.condition_consistency_weight > 0:
                    warmup = max(0, int(getattr(self.args, "condition_consistency_warmup", 0)))
                    consistency_factor = 1.0 if warmup <= 0 else min(1.0, float(ep + 1) / float(warmup))
                    perturbed_cond, delta_cond = self.condition_consistency.perturb_condition(cond)
                    pert_out, _, pert_hidden = self._forward_batch(
                        pos,
                        fx,
                        perturbed_cond,
                        y=None,
                        decode_target=False,
                        apply_hodge=self._should_apply_hodge("train"),
                        return_hidden=True,
                    )
                    condition_consistency_loss, condition_stats = self.condition_consistency(
                        reference_hidden=penultimate,
                        reference_out=out,
                        perturbed_hidden=pert_hidden,
                        perturbed_out=pert_out,
                        delta_cond=delta_cond,
                    )
                    loss = loss + (
                        self.args.condition_consistency_weight * consistency_factor * condition_consistency_loss
                    )
                    condition_consistency_meter += condition_stats["condition_consistency"].item()
                    condition_perturb_meter += condition_stats["condition_perturb_norm"].item()

                train_loss += loss.item()
                self._ensure_finite("train_step_total_loss", loss=loss)
                optimizer.zero_grad()
                loss.backward()

                if self.args.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.args.max_grad_norm)
                optimizer.step()

                if bool(getattr(self.args, "use_ema", 0)) and ep >= int(
                    getattr(self.args, "ema_start_epoch", 150)
                ):
                    self._update_ema()

                if self.args.scheduler == "OneCycleLR":
                    scheduler.step()

            if self.args.scheduler in {"CosineAnnealingLR", "StepLR"}:
                scheduler.step()

            train_loss = train_loss / self.args.ntrain
            print(f"Epoch {ep} Train loss : {train_loss:.5f}")
            print(f"sup_loss:{sup_loss_meter / self.args.ntrain:.6f}")
            if (
                (getattr(self.args, "use_drivaer_split_loss", 0) or getattr(self.args, "use_drivaer_mixed_loss", 0))
                and self.args.dynamics == "drivAerml"
            ):
                print(
                    f"drivaer_pressure_loss:{drivaer_pressure_loss_meter / self.args.ntrain:.6f} "
                    f"drivaer_velocity_loss:{drivaer_velocity_loss_meter / self.args.ntrain:.6f} "
                    f"drivaer_wake_loss:{drivaer_wake_loss_meter / self.args.ntrain:.6f}"
                )
            if getattr(self.args, "use_direction_aux_loss", 0):
                print(f"direction_aux_loss:{direction_aux_meter / self.args.ntrain:.6f}")
            if self.condition_adapter is not None and self.args.lambda_adapter > 0:
                print(f"adapter_reg:{adapter_reg_meter / self.args.ntrain:.6f}")
            if self.rff_spectral_branch is not None:
                print(
                    f"spectral_reg:{spectral_reg_meter / self.args.ntrain:.6f} "
                    f"spectral_output_l2:{spectral_output_meter / self.args.ntrain:.6f}"
                )
            if self.patch_spectral_adapter is not None:
                print(
                    f"patch_spectral_reg:{patch_spectral_reg_meter / self.args.ntrain:.6f} "
                    f"patch_spectral_fusion_l2:{patch_spectral_fusion_meter / self.args.ntrain:.6f} "
                    f"patch_spectral_z_norm:{patch_spectral_z_meter / self.args.ntrain:.6f} "
                    f"patch_spectral_output_l2:{patch_spectral_output_meter / self.args.ntrain:.6f} "
                    f"patch_spectral_gate_mean:{patch_spectral_gate_meter / self.args.ntrain:.6f}"
                )
            if self.local_dynamics_nonlocal is not None:
                print(f"local_dynamics_delta_cond_l2:{local_dynamics_delta_meter / self.args.ntrain:.6f}")
                print(f"local_dynamics_prompt_shift_l2:{local_dynamics_shift_meter / self.args.ntrain:.6f}")
            if self.output_residual_head is not None and self.args.lambda_output_residual > 0:
                print(f"output_residual_l2:{output_residual_meter / self.args.ntrain:.6f}")
            if self.intermediate_base_head is not None and self.args.lambda_intermediate_base > 0:
                print(
                    f"intermediate_base_sup:{intermediate_base_sup_meter / self.args.ntrain:.6f} "
                    f"intermediate_base_fuse_l2:{intermediate_base_fuse_meter / self.args.ntrain:.6f} "
                    f"intermediate_extra_sup:{intermediate_extra_sup_meter / self.args.ntrain:.6f} "
                    f"intermediate_hotspot_sup:{intermediate_hotspot_sup_meter / self.args.ntrain:.6f} "
                    f"intermediate_aux_factor:{intermediate_aux_factor:.6f}"
                )
            if self.drivaer_pressure_adapter is not None:
                print(
                    f"drivaer_adapter_reg:{drivaer_adapter_reg_meter / self.args.ntrain:.6f} "
                    f"drivaer_adapter_delta_l2:{drivaer_adapter_delta_meter / self.args.ntrain:.6f} "
                    f"drivaer_adapter_surface_delta_l2:{drivaer_adapter_surface_delta_meter / self.args.ntrain:.6f} "
                    f"drivaer_adapter_volume_delta_l2:{drivaer_adapter_volume_delta_meter / self.args.ntrain:.6f}"
                )
            if self.crash_angle_head is not None:
                print(f"crash_angle_head_l2:{crash_angle_head_meter / self.args.ntrain:.6f}")
            if self.parity_head is not None:
                print(f"parity_head_l2:{parity_head_meter / self.args.ntrain:.6f}")
            if self.crash_aligned_prompt is not None:
                print(
                    f"crash_align_params:"
                    f"a={self.crash_aligned_prompt.a.detach().item():.6f} "
                    f"alpha={torch.exp(self.crash_aligned_prompt.log_alpha.detach()).item():.6f} "
                    f"b={self.crash_aligned_prompt.b.detach().item():.6f}"
                )
            if self.weak_form is not None:
                print(
                    f"weak_continuity:{weak_cont_meter / self.args.ntrain:.6f} "
                    f"weak_momentum:{weak_mom_meter / self.args.ntrain:.6f}"
                )
            if self.dtchull_physics is not None:
                print(
                    f"dtchull_wall_bc:{dtchull_wall_meter / self.args.ntrain:.6f} "
                    f"dtchull_global_proxy:{dtchull_global_meter / self.args.ntrain:.6f}"
                )
                print(
                    f"dtchull_wall_flux:{dtchull_flux_meter / self.args.ntrain:.6f} "
                    f"dtchull_phys_total:{dtchull_phys_meter / self.args.ntrain:.6f}"
                )
            if self.light_physics is not None:
                light_weights = self._light_physics_weights()
                lambda_phys = self._light_physics_lambda(ep)
                eff_pde = lambda_phys * light_weights["pde"] * (light_phys_pde_meter / self.args.ntrain)
                eff_bc = lambda_phys * light_weights["bc"] * (light_phys_bc_meter / self.args.ntrain)
                eff_glob = lambda_phys * light_weights["glob"] * (light_phys_glob_meter / self.args.ntrain)
                print(
                    f"light_phys_pde:{light_phys_pde_meter / self.args.ntrain:.6f} "
                    f"light_phys_bc:{light_phys_bc_meter / self.args.ntrain:.6f} "
                    f"light_phys_glob:{light_phys_glob_meter / self.args.ntrain:.6f}"
                )
                print(
                    f"light_phys_lambda:{lambda_phys:.6f} "
                    f"light_phys_weights:{light_weights} "
                    f"light_phys_points:{light_phys_points_meter / self.args.ntrain:.2f}"
                )
                print(
                    f"light_phys_effective:pde={eff_pde:.6f} "
                    f"bc={eff_bc:.6f} glob={eff_glob:.6f}"
                )
            if self.dtchull_full_physics is not None:
                print(
                    f"dtc_full_continuity:{dtc_full_cont_meter / self.args.ntrain:.6f} "
                    f"dtc_full_alpha_transport:{dtc_full_alpha_meter / self.args.ntrain:.6f}"
                )
                print(
                    f"dtc_full_momentum:{dtc_full_mom_meter / self.args.ntrain:.6f} "
                    f"dtc_full_komega:{dtc_full_kw_meter / self.args.ntrain:.6f}"
                )
                print(
                    f"dtc_full_bc:{dtc_full_bc_meter / self.args.ntrain:.6f} "
                    f"dtc_full_farfield:{dtc_full_ff_meter / self.args.ntrain:.6f} "
                    f"dtc_full_freesurface:{dtc_full_fs_meter / self.args.ntrain:.6f}"
                )
                print(f"dtc_full_total:{dtc_full_total_meter / self.args.ntrain:.6f}")
            if self.nasa_full_physics is not None:
                print(
                    f"nasa_full_continuity:{nasa_full_cont_meter / self.args.ntrain:.6f} "
                    f"nasa_full_momentum:{nasa_full_mom_meter / self.args.ntrain:.6f}"
                )
                print(
                    f"nasa_full_energy:{nasa_full_energy_meter / self.args.ntrain:.6f} "
                    f"nasa_full_eos:{nasa_full_eos_meter / self.args.ntrain:.6f}"
                )
                print(
                    f"nasa_full_wall:{nasa_full_wall_meter / self.args.ntrain:.6f} "
                    f"nasa_full_farfield:{nasa_full_ff_meter / self.args.ntrain:.6f} "
                    f"nasa_full_entropy:{nasa_full_entropy_meter / self.args.ntrain:.6f}"
                )
                print(f"nasa_full_total:{nasa_full_total_meter / self.args.ntrain:.6f}")
            if self.aircraft_full_physics is not None:
                print(
                    f"aircraft_full_continuity:{aircraft_full_cont_meter / self.args.ntrain:.6f} "
                    f"aircraft_full_momentum:{aircraft_full_mom_meter / self.args.ntrain:.6f}"
                )
                print(
                    f"aircraft_full_energy:{aircraft_full_energy_meter / self.args.ntrain:.6f} "
                    f"aircraft_full_eos:{aircraft_full_eos_meter / self.args.ntrain:.6f}"
                )
                print(
                    f"aircraft_full_wall:{aircraft_full_wall_meter / self.args.ntrain:.6f} "
                    f"aircraft_full_farfield:{aircraft_full_ff_meter / self.args.ntrain:.6f}"
                )
                print(f"aircraft_full_total:{aircraft_full_total_meter / self.args.ntrain:.6f}")
            if self.crash_full_physics is not None:
                print(
                    f"crash_full_kinematic:{crash_full_kin_meter / self.args.ntrain:.6f} "
                    f"crash_full_momentum:{crash_full_mom_meter / self.args.ntrain:.6f}"
                )
                print(
                    f"crash_full_constitutive:{crash_full_const_meter / self.args.ntrain:.6f} "
                    f"crash_full_init:{crash_full_init_meter / self.args.ntrain:.6f} "
                    f"crash_full_contact:{crash_full_contact_meter / self.args.ntrain:.6f}"
                )
                print(f"crash_full_total:{crash_full_total_meter / self.args.ntrain:.6f}")
            if self.crash_aux_regularizer is not None:
                print(
                    f"crash_hotspot_loss:{crash_aux_hotspot_meter / self.args.ntrain:.6f} "
                    f"crash_nonneg_loss:{crash_aux_nonneg_meter / self.args.ntrain:.6f}"
                )
                print(
                    f"crash_aux_total:{crash_aux_total_meter / self.args.ntrain:.6f} "
                    f"crash_hotspot_ratio:{crash_hotspot_ratio_meter / self.args.ntrain:.6f}"
                )
            if bool(getattr(self.args, "use_crash_residual_ohem", 0)):
                print(f"crash_residual_ohem:{crash_residual_ohem_meter / self.args.ntrain:.6f}")
            if bool(getattr(self.args, "use_crash_soft_ohem", 0)):
                print(f"crash_soft_ohem:{crash_soft_ohem_meter / self.args.ntrain:.6f}")
            if bool(getattr(self.args, "use_crash_frequency_loss", 0)):
                print(f"crash_frequency_loss:{crash_frequency_loss_meter / self.args.ntrain:.6f}")
            if self.condition_consistency is not None and self.args.condition_consistency_weight > 0:
                print(
                    f"condition_consistency:{condition_consistency_meter / self.args.ntrain:.6f} "
                    f"condition_perturb_norm:{condition_perturb_meter / self.args.ntrain:.6f}"
                )
            if self.light_physics_dwa is not None:
                self.light_physics_dwa.update(
                    {
                        "pde": light_phys_pde_meter / self.args.ntrain,
                        "bc": light_phys_bc_meter / self.args.ntrain,
                        "glob": light_phys_glob_meter / self.args.ntrain,
                    },
                    sup_mean=sup_loss_meter / self.args.ntrain,
                    lambda_value=self._light_physics_lambda(ep),
                )
            train_loss_list.append(train_loss)

            rel_err = self.vali()
            print(f"rel_err:{rel_err}")
            test_loss_list.append(rel_err)

            if ep % 100 == 0:
                print("save models")
                self._save_checkpoint()

            if ep % 10 == 0:
                if not os.path.exists("./training_logs"):
                    os.makedirs("./training_logs")
                print("save logs")
                np.save(os.path.join("./training_logs", self.args.save_name + "_train_loss.npy"), np.array(train_loss_list))
                np.save(os.path.join("./training_logs", self.args.save_name + "_test_loss.npy"), np.array(test_loss_list))

        if bool(getattr(self.args, "use_ema", 0)):
            self._apply_ema()
        print("final save models")
        self._save_checkpoint()
        if not os.path.exists("./training_logs"):
            os.makedirs("./training_logs")
        print("final training logs")
        np.save(os.path.join("./training_logs", self.args.save_name + "_train_loss.npy"), np.array(train_loss_list))
        np.save(os.path.join("./training_logs", self.args.save_name + "_test_loss.npy"), np.array(test_loss_list))

    def _evaluate_loader(self, loader):
        rel_err = 0.0
        rel_err_split = 0.0
        rel_err_split_max = 0.0
        mse = 0.0
        mae = 0.0
        raw_div_l2 = 0.0
        proj_div_l2 = 0.0
        raw_wall_flux = 0.0
        proj_wall_flux = 0.0
        myloss = L2Loss(size_average=False)
        case_id = 0

        if self.learnable_dynamics_prompt is not None:
            self.learnable_dynamics_prompt.eval()
        if self.learnable_prompt_fusion is not None:
            self.learnable_prompt_fusion.eval()
        if self.patch_spectral_adapter is not None:
            self.patch_spectral_adapter.eval()
        if self.crash_aligned_prompt is not None:
            self.crash_aligned_prompt.eval()
        if self.prompt_adapter is not None:
            self.prompt_adapter.eval()
        if self.prompt_calibrator is not None:
            self.prompt_calibrator.eval()
        if self.local_dynamics_nonlocal is not None:
            self.local_dynamics_nonlocal.eval()
        if self.condition_adapter is not None:
            self.condition_adapter.eval()
        if self.output_residual_head is not None:
            self.output_residual_head.eval()
        if self.intermediate_base_head is not None:
            self.intermediate_base_head.eval()
        if self.drivaer_pressure_adapter is not None:
            self.drivaer_pressure_adapter.eval()
        if self.crash_angle_head is not None:
            self.crash_angle_head.eval()
        if self.parity_head is not None:
            self.parity_head.eval()
        if self.hodge_projector is not None:
            self.hodge_projector.eval()
        if self.weak_form is not None:
            self.weak_form.eval()
        if self.dtchull_physics is not None:
            self.dtchull_physics.eval()
        if self.light_physics is not None:
            self.light_physics.eval()
        if self.dtchull_full_physics is not None:
            self.dtchull_full_physics.eval()
        if self.nasa_full_physics is not None:
            self.nasa_full_physics.eval()
        if self.aircraft_full_physics is not None:
            self.aircraft_full_physics.eval()
        if self.crash_full_physics is not None:
            self.crash_full_physics.eval()
        if self.condition_consistency is not None:
            self.condition_consistency.eval()
        with torch.no_grad():
            for pos, fx, cond, y in loader:
                case_id += 1
                pos, fx, cond, y = pos.cuda(), fx.cuda(), cond.cuda(), y.cuda()
                out, y, aux_stats = self._forward_batch(
                    pos,
                    fx,
                    cond,
                    y=y,
                    apply_hodge=self._should_apply_hodge("eval"),
                    return_stats=True,
                )
                tl = myloss(out, y).item()
                mse += (out - y).pow(2).mean(dim=1).mean(dim=1).sum().item()
                mae += torch.abs(out - y).mean(dim=1).mean(dim=1).sum().item()
                rel_err += tl
                denom = torch.abs(y).clamp_min(1e-8)
                rel_ratio = torch.abs(out - y) / denom
                rel_err_split += torch.mean(torch.mean(rel_ratio, dim=0), dim=0)
                rel_err_split_max += torch.max(torch.max(rel_ratio, dim=0)[0], dim=0)[0]
                if "raw_div_l2" in aux_stats:
                    raw_div_l2 += aux_stats["raw_div_l2"].item()
                    proj_div_l2 += aux_stats["proj_div_l2"].item()
                    raw_wall_flux += aux_stats["raw_wall_flux"].item()
                    proj_wall_flux += aux_stats["proj_wall_flux"].item()
                if case_id < self.args.vis_num:
                    print("visual: ", case_id)
                    visual(pos, y, out, self.args, case_id)

        rel_err /= self.args.ntest
        mse /= self.args.ntest
        mae /= self.args.ntest
        rel_err_split /= self.args.ntest
        rel_err_split_max /= self.args.ntest
        print(f"test rel_err:{rel_err}")
        print(f"test mse:{mse}")
        print(f"test mae:{mae}")
        print(f"test rel_err split:{rel_err_split}")
        print(f"test rel_err split max:{rel_err_split_max}")
        if self._should_apply_hodge("eval"):
            print(f"raw_div_l2:{raw_div_l2 / self.args.ntest}")
            print(f"proj_div_l2:{proj_div_l2 / self.args.ntest}")
            print(f"raw_wall_flux:{raw_wall_flux / self.args.ntest}")
            print(f"proj_wall_flux:{proj_wall_flux / self.args.ntest}")

    def test(self):
        self._load_checkpoint()
        self.model.eval()
        self._ensure_retrieval_index()
        if not os.path.exists("./results/" + self.args.save_name + "/"):
            os.makedirs("./results/" + self.args.save_name + "/")
        self._evaluate_loader(self.test_loader)

    def test_full_mesh(self):
        self._load_checkpoint()
        self.model.eval()
        self._ensure_retrieval_index()
        if not os.path.exists("./results/" + self.args.save_name + "/"):
            os.makedirs("./results/" + self.args.save_name + "/")
        self._evaluate_loader(self.test_loader_full)

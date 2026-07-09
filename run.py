import os
import argparse
import random
import matplotlib.pyplot as plt
import numpy as np
from tqdm import *

parser = argparse.ArgumentParser('Fine-Tuning Neural Simulators')

## training
parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
parser.add_argument('--backbone_lr_scale', type=float, default=1.0,
                    help='scale factor applied to backbone lr during fine-tuning when using downstream modules')
parser.add_argument('--epochs', type=int, default=500, help='maximum epochs')
parser.add_argument('--weight_decay', type=float, default=1e-5, help='optimizer weight decay')
parser.add_argument('--pct_start', type=float, default=0.3, help='oncycle lr schedule')
parser.add_argument('--batch-size', type=int, default=8, help='batch size')
parser.add_argument("--gpu", type=str, default='0', help="GPU index to use")
parser.add_argument('--max_grad_norm', type=float, default=None, help='make the training stable')
parser.add_argument('--optimizer', type=str, default='AdamW', help='optimizer type, select from Adam, AdamW')
parser.add_argument('--scheduler', type=str, default='OneCycleLR',
                    help='learning rate scheduler, select from [OneCycleLR, CosineAnnealingLR, StepLR]')
parser.add_argument('--step_size', type=int, default=100, help='step size for StepLR scheduler')
parser.add_argument('--gamma', type=float, default=0.5, help='decay parameter for StepLR scheduler')
parser.add_argument('--seed', type=int, default=42, help='random seed')

## data
parser.add_argument('--data_path', type=str, default='./data', help='data folder, should change accordingly')
parser.add_argument('--loader', type=str, default='airfoil', help='type of data loader')
parser.add_argument('--ntrain', type=int, default=1000, help='training data numbers')
parser.add_argument('--ntest', type=int, default=200, help='test data numbers')
parser.add_argument('--normalize', type=bool, default=False, help='make normalization to output')
parser.add_argument('--norm_type', type=str, default='UnitTransformer',
                    help='dataset normalize type. select from [UnitTransformer, UnitGaussianNormalizer, MaxAbsNormalizer, MinMaxNormalizer]')
parser.add_argument('--geotype', type=str, default='unstructured',
                    help='select from [unstructured, structured_1D, structured_2D, structured_3D]')
parser.add_argument('--space_dim', type=int, default=2, help='position information dimension')
parser.add_argument('--fun_dim', type=int, default=0, help='input observation dimension')
parser.add_argument('--out_dim', type=int, default=1, help='output observation dimension')
parser.add_argument('--aircraft_surface_scalar', type=str, default='none',
                    help='AirCraft optional feature override. select from [none, streamwise]')
parser.add_argument('--aircraft_streamwise_scale', type=float, default=1.0,
                    help='scale factor for the AirCraft streamwise scalar')

## task
parser.add_argument('--task', type=str, default='steady',
                    help='select from [steady, GeoPT_finetune]')
parser.add_argument('--dynamics', type=str, default='hull',
                    help='select from [hull, craft, drivAerml, nasa, crash]')
parser.add_argument('--craft_prompt_mode', type=str, default='legacy',
                    help='craft prompt mode. select from [legacy, surface_aware]')
parser.add_argument('--craft_surface_incidence_scale', type=float, default=0.25,
                    help='incidence contribution scale for the surface_aware craft prompt')
parser.add_argument('--drivaer_prompt_mode', type=str, default='legacy',
                    help='DrivAerML prompt mode. select from [legacy, surface_aware, streamwise, hybrid]')
parser.add_argument('--drivaer_prompt_incidence_scale', type=float, default=0.20,
                    help='normal/direction incidence contribution scale for DrivAerML surface_aware prompt')
parser.add_argument('--drivaer_prompt_streamwise_scale', type=float, default=0.10,
                    help='streamwise x contribution scale for DrivAerML streamwise/hybrid prompt')
parser.add_argument('--drivaer_prompt_sdf_scale', type=float, default=0.05,
                    help='log-SDF contribution scale for DrivAerML hybrid prompt')
parser.add_argument('--crash_prompt_mode', type=str, default='legacy',
                    help='crash prompt mode. select from [legacy, impact_proj, impact_normal, impact_hybrid]')
parser.add_argument('--use_crash_aligned_prompt', type=int, default=0,
                    help='enable the crash-specific impact-aligned frame + fixed-direction prompt reparameterization')
parser.add_argument('--crash_align_init_a', type=float, default=0.3,
                    help='initial a in g(x)=a*(1-xi)^alpha+b for the crash aligned prompt')
parser.add_argument('--crash_align_init_alpha', type=float, default=1.0,
                    help='initial alpha in g(x)=a*(1-xi)^alpha+b for the crash aligned prompt')
parser.add_argument('--crash_align_init_b', type=float, default=0.0,
                    help='initial b in g(x)=a*(1-xi)^alpha+b for the crash aligned prompt')
parser.add_argument('--crash_align_head_only_epochs', type=int, default=10,
                    help='number of warmup epochs that train only (a, alpha, b) and the final output head')
parser.add_argument('--crash_sampling_mode', type=str, default='random',
                    help='crash sampling mode. select from [random, hotspot_mix, spatial_hotspot]')
parser.add_argument('--crash_sampling_size', type=int, default=100000,
                    help='number of crash points sampled from each case during training/eval when full_mesh is disabled')
parser.add_argument('--crash_sampling_hotspot_quantile', type=float, default=0.95,
                    help='hotspot quantile used by crash hotspot-mix sampling')
parser.add_argument('--crash_sampling_focus_ratio', type=float, default=0.7,
                    help='fraction of sampled crash points drawn from hotspot regions in hotspot-mix mode')
parser.add_argument('--crash_dynamic_sampling', type=int, default=0,
                    help='cycle through precomputed disjoint crash point views across training epochs')
parser.add_argument('--crash_dynamic_views', type=int, default=8,
                    help='number of training views used by dynamic crash sampling')
parser.add_argument('--crash_online_resample', type=int, default=0,
                    help='shift 100k windows through the stored crash point pool every dynamic-sampling cycle')
parser.add_argument('--crash_online_cycle_shift', type=int, default=37123,
                    help='point offset applied when repartitioning online dynamic crash views')
parser.add_argument('--crash_sampling_spatial_ratio', type=float, default=0.5,
                    help='fraction of spatial-hotspot samples reserved for voxel coverage')
parser.add_argument('--crash_sampling_stratified_hotspot_ratio', type=float, default=0.25,
                    help='fraction of spatial-hotspot samples reserved for high-stress points')
parser.add_argument('--crash_sampling_grid_resolution', type=int, default=64,
                    help='3D voxel resolution used to select spatially representative crash points')
parser.add_argument('--crash_target_transform', type=str, default='none',
                    help='target transform for crash Tmax regression. select from [none, log1p, sqrt]')
parser.add_argument('--crash_target_eps', type=float, default=1e-6,
                    help='stability epsilon used by crash target transforms')
parser.add_argument('--use_crash_aux_loss', type=int, default=0,
                    help='enable crash-specific auxiliary losses (hotspot weighting + nonnegative penalty)')
parser.add_argument('--crash_hotspot_loss_weight', type=float, default=0.0,
                    help='weight of the crash hotspot-focused auxiliary loss')
parser.add_argument('--crash_nonneg_loss_weight', type=float, default=0.0,
                    help='weight of the crash non-negative auxiliary penalty')
parser.add_argument('--crash_aux_hotspot_quantile', type=float, default=0.95,
                    help='hotspot quantile used by the crash auxiliary loss')
parser.add_argument('--crash_aux_hotspot_boost', type=float, default=2.0,
                    help='extra multiplicative boost applied to crash hotspot points in the auxiliary loss')
parser.add_argument('--crash_aux_nonneg_floor', type=float, default=0.0,
                    help='minimum allowed crash stress used by the auxiliary non-negative penalty')
parser.add_argument('--crash_aux_use_huber', type=int, default=1,
                    help='use Huber loss instead of MSE inside the crash hotspot auxiliary term')
parser.add_argument('--crash_aux_warmup', type=int, default=20,
                    help='warmup epochs before fully enabling the crash auxiliary loss')
parser.add_argument('--use_crash_residual_ohem', type=int, default=0,
                    help='focus an auxiliary relative-L2 term on points with the largest current crash residuals')
parser.add_argument('--crash_residual_ohem_ratio', type=float, default=0.2,
                    help='fraction of points selected by online crash residual hard-example mining')
parser.add_argument('--crash_residual_ohem_weight', type=float, default=0.0,
                    help='weight of the online residual hard-example loss')
parser.add_argument('--crash_residual_ohem_start_epoch', type=int, default=50,
                    help='first epoch that enables online residual hard-example mining')
parser.add_argument('--crash_residual_ohem_ramp_epochs', type=int, default=20,
                    help='linear ramp duration for online residual hard-example mining')
parser.add_argument('--use_crash_soft_ohem', type=int, default=0,
                    help='apply a continuous detached-residual weighting loss over all crash points')
parser.add_argument('--crash_soft_ohem_weight', type=float, default=0.0,
                    help='weight of the continuous residual-weighted crash loss')
parser.add_argument('--crash_soft_ohem_power', type=float, default=1.5,
                    help='power used to turn normalized residuals into soft hard-example weights')
parser.add_argument('--crash_soft_ohem_max_weight', type=float, default=5.0,
                    help='maximum per-point weight in the soft hard-example loss')
parser.add_argument('--use_crash_frequency_loss', type=int, default=0,
                    help='match local prediction/label Haar coefficients for crash stress patches')
parser.add_argument('--crash_frequency_loss_weight', type=float, default=0.0,
                    help='weight of local crash frequency-domain output supervision')
parser.add_argument('--crash_frequency_loss_centers', type=int, default=4096,
                    help='maximum number of patch centers used by crash frequency-domain loss')
parser.add_argument('--crash_frequency_loss_start_epoch', type=int, default=50,
                    help='first epoch that enables crash frequency-domain output supervision')
parser.add_argument('--crash_frequency_loss_ramp_epochs', type=int, default=20,
                    help='linear ramp duration for crash frequency-domain output supervision')
parser.add_argument('--use_crash_angle_head', type=int, default=0,
                    help='enable a zero-init angle-bucket residual head for crash outputs')
parser.add_argument('--crash_angle_head_hidden', type=int, default=64,
                    help='hidden width of the crash angle-bucket residual head')
parser.add_argument('--crash_angle_bucket_deg', type=float, default=10.0,
                    help='bucket threshold in degrees for the crash angle-bucket residual head')
parser.add_argument('--crash_angle_bucket_embed_dim', type=int, default=16,
                    help='embedding width used by the crash angle-bucket residual head')
parser.add_argument('--prompt_mode', type=str, default='manual',
                    help='prompt builder mode. select from [manual, variational]')
parser.add_argument('--use_learnable_dynamics_prompt', type=int, default=0,
                    help='replace the hand-crafted prompt with a trainable local dynamics prompt generator')
parser.add_argument('--learnable_dynamics_hidden', type=int, default=64,
                    help='hidden width of the collaborator-style local dynamics prompt generator')
parser.add_argument('--use_learnable_prompt_fusion', type=int, default=0,
                    help='couple manual prompt and learnable prompt through a zero-init residual fusion module')
parser.add_argument('--learnable_prompt_fusion_hidden', type=int, default=32,
                    help='hidden width of the zero-init learnable prompt fusion module')
parser.add_argument('--backbone_prompt_source', type=str, default='auto',
                    help='prompt used by the backbone. select from [auto, manual, learnable, learnable_detached, fused, fused_detached]')
parser.add_argument('--use_rff_spectral_branch', type=int, default=0,
                    help='enable the downstream-only random Fourier spectral branch')
parser.add_argument('--rff_spectral_train_mode', type=str, default='spectral_only',
                    help='training mode for the spectral branch. select from [spectral_only, joint_finetune]')
parser.add_argument('--rff_spectral_layers', type=str, default='4',
                    help='comma separated hidden block indices that receive spectral residual injection')
parser.add_argument('--rff_spectral_output_mode', type=str, default='hidden',
                    help='how the spectral branch is attached. select from [hidden, output_residual]')
parser.add_argument('--rff_spectral_dim', type=int, default=64,
                    help='number of random Fourier frequencies used by the spectral branch')
parser.add_argument('--rff_spectral_depth', type=int, default=1,
                    help='number of Transolver-style attention blocks used inside the spectral branch')
parser.add_argument('--rff_spectral_heads', type=int, default=8,
                    help='number of heads used by the spectral attention branch')
parser.add_argument('--rff_spectral_slice_num', type=int, default=32,
                    help='slice token count used by the spectral attention branch')
parser.add_argument('--rff_spectral_scale', type=float, default=1.0,
                    help='std/scale of the fixed random Fourier projection matrix')
parser.add_argument('--rff_spectral_seed', type=int, default=42,
                    help='random seed used to build the fixed random Fourier projection matrix')
parser.add_argument('--lambda_rff_spectral', type=float, default=0.0,
                    help='optional regularization weight applied to the spectral branch output norm')
parser.add_argument('--use_patch_spectral_adapter', type=int, default=0,
                    help='enable local patch DCT spectral adapter fused into Transolver hidden states')
parser.add_argument('--patch_spectral_layers', type=str, default='4,6',
                    help='comma separated hidden block indices that receive patch spectral fusion')
parser.add_argument('--patch_spectral_k', type=int, default=16,
                    help='local KNN patch size used by the patch spectral adapter')
parser.add_argument('--patch_spectral_q_dim', type=int, default=7,
                    help='patch signal width used by the patch spectral adapter')
parser.add_argument('--patch_spectral_hidden', type=int, default=64,
                    help='hidden width of the frequency-domain adapter inside patch spectral module')
parser.add_argument('--patch_spectral_z_dim', type=int, default=64,
                    help='per-point feature width produced by patch spectral pooling')
parser.add_argument('--patch_spectral_knn_chunk', type=int, default=512,
                    help='chunk size for memory-safe KNN distance computation in patch spectral adapter')
parser.add_argument('--patch_spectral_candidate_size', type=int, default=4096,
                    help='number of candidate points used for approximate patch KNN; <=0 uses all points')
parser.add_argument('--patch_spectral_surface_eps', type=float, default=1e-6,
                    help='surface/volume split threshold for hull patch spectral features')
parser.add_argument('--patch_spectral_waterline', type=float, default=0.0,
                    help='waterline height in the aligned vertical coordinate for hull patch spectral features')
parser.add_argument('--patch_spectral_nasa_stream_eta', type=float, default=0.5,
                    help='NASA streamwise-order metric weight for cross-stream distance')
parser.add_argument('--patch_spectral_hull_stream_weight', type=float, default=1.0,
                    help='DTCHull patch ordering weight for streamwise distance')
parser.add_argument('--patch_spectral_hull_waterline_weight', type=float, default=0.5,
                    help='DTCHull patch ordering weight for waterline distance')
parser.add_argument('--patch_spectral_hull_perp_weight', type=float, default=0.5,
                    help='DTCHull patch ordering weight for cross-stream distance')
parser.add_argument('--patch_spectral_crash_stream_weight', type=float, default=1.0,
                    help='Crash patch ordering weight for impact-direction distance')
parser.add_argument('--patch_spectral_crash_perp_weight', type=float, default=0.3,
                    help='Crash patch ordering weight for cross-impact distance')
parser.add_argument('--patch_spectral_topk_pool', type=int, default=4,
                    help='number of high-response patch tokens used by crash top-k pooling')
parser.add_argument('--patch_spectral_feature_mode', type=str, default='basic',
                    help='dataset-specific patch signal mode; NASA supports [basic, abspos, cp_abs, adapter_like, adapter_like_coords, adapter_basic]')
parser.add_argument('--patch_spectral_transform', type=str, default='auto',
                    help='patch spectral transform. select from [auto, dct, wave, haar]')
parser.add_argument('--patch_spectral_low_freq_modes', type=int, default=0,
                    help='if >0, only the first R spectral coefficients receive trainable updates')
parser.add_argument('--patch_spectral_output_mode', type=str, default='hidden',
                    help='how patch spectral features are attached. select from [hidden, output_residual]')
parser.add_argument('--patch_spectral_train_mode', type=str, default='joint_finetune',
                    help='training mode for patch spectral adapter. select from [joint_finetune, spectral_only]')
parser.add_argument('--patch_spectral_prompt_source', type=str, default='backbone',
                    help='prompt used to build PatchSpectral local coordinates. select from [backbone, manual, manual_detached, learnable, learnable_detached, fused, fused_detached]')
parser.add_argument('--patch_spectral_use_gate', type=int, default=0,
                    help='enable a learnable sigmoid gate when patch spectral features are fused back to the backbone/output')
parser.add_argument('--patch_spectral_gate_hidden', type=int, default=0,
                    help='hidden width of patch spectral gate MLP; <=0 reuses patch_spectral_hidden')
parser.add_argument('--patch_spectral_gate_init', type=float, default=0.5,
                    help='initial sigmoid value for patch spectral gates')
parser.add_argument('--patch_spectral_use_case_scale', type=int, default=0,
                    help='enable a learned case-level scale on patch output residuals')
parser.add_argument('--patch_spectral_case_scale_hidden', type=int, default=32,
                    help='hidden width of the case-level patch residual scale head')
parser.add_argument('--patch_spectral_use_hotspot_scale', type=int, default=0,
                    help='enable a learned pointwise hotspot scale on patch output residuals')
parser.add_argument('--patch_spectral_hotspot_scale_hidden', type=int, default=32,
                    help='hidden width of the hotspot patch residual scale head')
parser.add_argument('--patch_spectral_use_hotspot_mask', type=int, default=0,
                    help='enable a learned case-relative hotspot mask on patch output residuals')
parser.add_argument('--patch_spectral_hotspot_mask_hidden', type=int, default=32,
                    help='hidden width of the hotspot mask head')
parser.add_argument('--patch_spectral_hotspot_mask_init', type=float, default=0.9,
                    help='initial average sigmoid value for the hotspot mask head')
parser.add_argument('--patch_spectral_secondary_k', type=int, default=0,
                    help='optional second crash patch size for multi-scale patch spectral pooling')
parser.add_argument('--patch_spectral_crash_knn_normal_weight', type=float, default=0.0,
                    help='extra crash KNN weight for aligned normal-response mismatch')
parser.add_argument('--patch_spectral_freq_mixer', type=str, default='mlp',
                    help='frequency coefficient adapter type. select from [mlp, conv]')
parser.add_argument('--patch_spectral_freq_mixer_kernel', type=int, default=3,
                    help='Conv1D kernel size when patch_spectral_freq_mixer=conv')
parser.add_argument('--patch_spectral_use_coeff_stats', type=int, default=0,
                    help='append low/mid spectral coefficient statistics to patch spectral pooling')
parser.add_argument('--lambda_patch_spectral', type=float, default=0.0,
                    help='optional regularization weight applied to the patch spectral coefficient delta')
parser.add_argument('--use_drivaer_split_loss', type=int, default=0,
                    help='train DrivAerML with pressure rel-L2 on all points and velocity rel-L2 on volume points')
parser.add_argument('--use_drivaer_mixed_loss', type=int, default=0,
                    help='train DrivAerML with final full rel-L2 plus split pressure/velocity auxiliary losses')
parser.add_argument('--drivaer_full_loss_weight', type=float, default=1.0,
                    help='full rel-L2 weight used by DrivAerML mixed loss')
parser.add_argument('--drivaer_pressure_loss_weight', type=float, default=1.0,
                    help='pressure loss weight for DrivAerML split loss')
parser.add_argument('--drivaer_surface_pressure_loss_weight', type=float, default=0.0,
                    help='extra surface-only pressure rel-L2 weight for DrivAerML split loss')
parser.add_argument('--drivaer_volume_pressure_loss_weight', type=float, default=0.0,
                    help='extra volume-only pressure rel-L2 weight for DrivAerML split loss')
parser.add_argument('--drivaer_velocity_loss_weight', type=float, default=1.0,
                    help='volume velocity loss weight for DrivAerML split loss')
parser.add_argument('--drivaer_wake_loss_weight', type=float, default=0.0,
                    help='extra DrivAerML velocity rel-L2 weight on downstream wake volume points')
parser.add_argument('--drivaer_wake_x_norm_threshold', type=float, default=0.6,
                    help='normalized x threshold for DrivAerML wake velocity loss')
parser.add_argument('--drivaer_split_surface_eps', type=float, default=1e-6,
                    help='surface threshold for DrivAerML split loss')
parser.add_argument('--drivaer_require_volume', type=int, default=1,
                    help='require nonzero DrivAerML volume points during loading; set 0 only for surface-only ablations')
parser.add_argument('--use_drivaer_pressure_adapter', type=int, default=0,
                    help='enable DrivAerML pressure-safe region calibration adapter')
parser.add_argument('--drivaer_pressure_adapter_hidden', type=int, default=64,
                    help='hidden width of the DrivAerML pressure-safe adapter')
parser.add_argument('--drivaer_pressure_adapter_case_dim', type=int, default=64,
                    help='case geometry token width used by the DrivAerML pressure-safe adapter')
parser.add_argument('--drivaer_pressure_adapter_use_case_token', type=int, default=0,
                    help='condition DrivAerML region affine calibration on pooled geometry token')
parser.add_argument('--drivaer_pressure_adapter_use_residual', type=int, default=0,
                    help='enable prediction-aware tiny pressure residual in the DrivAerML adapter')
parser.add_argument('--drivaer_pressure_adapter_use_velocity', type=int, default=0,
                    help='enable optional volume-only velocity residual in the DrivAerML adapter')
parser.add_argument('--drivaer_pressure_adapter_head_mode', type=str, default='shared',
                    help='pressure residual head sharing. select from [shared, surface_volume, region]')
parser.add_argument('--drivaer_pressure_adapter_detach_baseline', type=int, default=0,
                    help='detach GeoPT baseline output/hidden so only the DrivAerML pressure adapter trains')
parser.add_argument('--drivaer_pressure_adapter_scale_max', type=float, default=0.01,
                    help='maximum region-wise pressure multiplicative correction')
parser.add_argument('--drivaer_pressure_adapter_bias_scale', type=float, default=10.0,
                    help='maximum region-wise pressure bias correction in decoded pressure units')
parser.add_argument('--drivaer_pressure_adapter_surface_gamma_max', type=float, default=0.05,
                    help='maximum surface pressure residual gate')
parser.add_argument('--drivaer_pressure_adapter_volume_gamma_max', type=float, default=0.10,
                    help='maximum volume pressure residual gate')
parser.add_argument('--drivaer_pressure_adapter_velocity_gamma_max', type=float, default=0.05,
                    help='maximum volume velocity residual gate')
parser.add_argument('--drivaer_pressure_adapter_pressure_scale', type=float, default=500.0,
                    help='pressure scale used to normalize adapter prediction-aware features and regularization')
parser.add_argument('--drivaer_pressure_adapter_residual_scale', type=float, default=100.0,
                    help='decoded pressure scale of the tiny residual correction before gamma gating')
parser.add_argument('--drivaer_pressure_adapter_velocity_scale', type=float, default=20.0,
                    help='decoded velocity scale of the optional volume velocity residual before gamma gating')
parser.add_argument('--drivaer_pressure_adapter_near_sdf_threshold', type=float, default=0.35,
                    help='log-SDF threshold used to split DrivAerML near-wall volume points')
parser.add_argument('--drivaer_pressure_adapter_sdf_scale', type=float, default=0.006,
                    help='SDF scale used by DrivAerML adapter log normalization')
parser.add_argument('--drivaer_pressure_adapter_sdf95', type=float, default=0.429,
                    help='approximate DrivAerML SDF 95-percentile used by adapter log normalization')
parser.add_argument('--drivaer_pressure_adapter_local_stat_mode', type=str, default='region',
                    help='prediction-aware p0 local-stat mode. select from [region, knn]')
parser.add_argument('--drivaer_pressure_adapter_local_stat_k', type=int, default=16,
                    help='number of same-branch neighbors used by DrivAerML adapter p0 local statistics')
parser.add_argument('--drivaer_pressure_adapter_local_stat_candidate_size', type=int, default=4096,
                    help='candidate subset size used by DrivAerML adapter local pressure statistics')
parser.add_argument('--drivaer_pressure_adapter_local_stat_chunk', type=int, default=512,
                    help='query chunk size used by DrivAerML adapter local pressure statistics')
parser.add_argument('--lambda_drivaer_pressure_adapter', type=float, default=0.0,
                    help='regularization weight on DrivAerML pressure adapter output magnitude')
parser.add_argument('--use_direction_aux_loss', type=int, default=0,
                    help='enable direction alignment auxiliary supervision for craft/hull/drivAerml')
parser.add_argument('--direction_aux_weight', type=float, default=-1.0,
                    help='override weight for the direction auxiliary loss; <0 uses task-specific defaults')
parser.add_argument('--var_prompt_k', type=int, default=8,
                    help='graph neighborhood size for the variational prompt solver')
parser.add_argument('--var_prompt_subsample', type=int, default=512,
                    help='coarse subsample size used by the variational prompt solver')
parser.add_argument('--var_prompt_lambda', type=float, default=0.1,
                    help='Tikhonov weight in (L + lambda I) phi = b')
parser.add_argument('--var_prompt_sigma', type=float, default=1.0,
                    help='Gaussian kernel width used in the variational prompt graph, <=0 means adaptive local sigma')
parser.add_argument('--var_prompt_alpha', type=float, default=0.5,
                    help='blend ratio between manual vector and variational vector correction')
parser.add_argument('--var_prompt_cache', type=int, default=0,
                    help='enable basic disk cache for variational prompt tensors')
parser.add_argument('--prompt_field_mode', type=str, default='heuristic',
                    help='prompt field mode. select from [heuristic, variational, hybrid]')
parser.add_argument('--prompt_field_solver', type=str, default='graph_diffusion',
                    help='variational prompt solver. select from [graph_diffusion, harmonic, screened_poisson]')
parser.add_argument('--prompt_anchor_count', type=int, default=128,
                    help='number of anchors for variational prompt construction')
parser.add_argument('--prompt_graph_k', type=int, default=8,
                    help='graph neighborhood size for variational prompt construction')
parser.add_argument('--prompt_diffusion_lambda', type=float, default=0.5,
                    help='smoothing strength for variational prompt construction')
parser.add_argument('--prompt_diffusion_steps', type=int, default=6,
                    help='iteration count for harmonic prompt refinement')
parser.add_argument('--prompt_interp_k', type=int, default=4,
                    help='number of anchors used when interpolating prompt fields back to all points')
parser.add_argument('--prompt_variational_alpha', type=float, default=0.15,
                    help='blend ratio for the variational vector correction')
parser.add_argument('--prompt_hybrid_alpha', type=float, default=0.5,
                    help='mixing coefficient in hybrid prompt: (1-alpha)*V_heuristic + alpha*V_pde')
parser.add_argument('--use_prompt_residual', type=int, default=0,
                    help='enable a zero-init residual prompt adapter')
parser.add_argument('--prompt_residual_hidden', type=int, default=64,
                    help='hidden width for the residual prompt adapter')
parser.add_argument('--prompt_residual_scale', type=float, default=1.0,
                    help='global scale for the residual prompt correction')
parser.add_argument('--use_local_dynamics_nonlocal', type=int, default=0,
                    help='enable a prompt-side LocalDynamicsNonLocal branch')
parser.add_argument('--local_dynamics_hidden', type=int, default=64,
                    help='hidden width of the LocalDynamicsNonLocal branch')
parser.add_argument('--local_dynamics_nonlocal_context', type=int, default=128,
                    help='number of context tokens used inside the LocalDynamicsNonLocal relation block')
parser.add_argument('--local_dynamics_nonlocal_reduction', type=int, default=2,
                    help='channel reduction ratio inside the LocalDynamicsNonLocal relation block')
parser.add_argument('--local_dynamics_cond_scale', type=float, default=1.0,
                    help='global scale applied to the local condition correction')
parser.add_argument('--use_prompt_calibrator', type=int, default=0,
                    help='enable a zero-init similarity-law prompt calibrator')
parser.add_argument('--prompt_calibrator_hidden', type=int, default=64,
                    help='hidden width of the prompt calibrator')
parser.add_argument('--prompt_calibrator_max_log_scale', type=float, default=0.4,
                    help='maximum absolute log-scale applied by the prompt calibrator')
parser.add_argument('--use_condition_frame', type=int, default=0,
                    help='enable condition-aligned coordinate/frame transforms')
parser.add_argument('--condition_frame_rotate_output', type=int, default=1,
                    help='inverse-rotate vector outputs back to the world frame when a condition frame is enabled')
parser.add_argument('--use_background_field', type=int, default=0,
                    help='add a simple analytic background field before computing the supervised loss')
parser.add_argument('--background_speed_scale', type=float, default=0.3,
                    help='speed scale used by the analytic background field')
parser.add_argument('--use_parity_head', type=int, default=0,
                    help='enable a zero-init odd/even parity residual head for sign-sensitive conditions')
parser.add_argument('--parity_head_hidden', type=int, default=64,
                    help='hidden width of the odd/even parity residual head')
parser.add_argument('--use_condition_adapter', type=int, default=0,
                    help='enable zero-init multi-channel condition adapters')
parser.add_argument('--condition_feature_mode', type=str, default='basic',
                    help='condition feature packing mode. select from [basic, compact, enhanced, compact_enhanced]')
parser.add_argument('--condition_include_prompt_delta', type=int, default=0,
                    help='append learnable-vs-manual prompt delta to adapter condition features when available')
parser.add_argument('--condition_surface_eps', type=float, default=1e-6,
                    help='surface threshold used by enhanced hull condition features')
parser.add_argument('--adapter_hidden_dim', type=int, default=128,
                    help='hidden width of the condition adapters')
parser.add_argument('--adapter_layers', type=str, default='0,2,4,6',
                    help='comma-separated backbone block indices where adapters are injected')
parser.add_argument('--adapter_mode', type=str, default='residual',
                    help='condition adapter mode. select from [residual, kan, spline_kan]')
parser.add_argument('--adapter_kan_grid_size', type=int, default=8,
                    help='grid size used by the KAN-style condition adapter')
parser.add_argument('--adapter_kan_grid_min', type=float, default=-2.0,
                    help='minimum normalized grid value used by the KAN-style condition adapter')
parser.add_argument('--adapter_kan_grid_max', type=float, default=2.0,
                    help='maximum normalized grid value used by the KAN-style condition adapter')
parser.add_argument('--adapter_kan_use_base', type=int, default=1,
                    help='whether to keep the base linear term inside the KAN-style condition adapter')
parser.add_argument('--adapter_kan_spline_order', type=int, default=3,
                    help='B-spline order used by the original-style spline KAN adapter')
parser.add_argument('--adapter_conditioning', type=str, default='flat',
                    help='condition routing strategy. select from [flat, hierarchical]')
parser.add_argument('--hierarchical_adapter_roles', type=str, default='',
                    help='optional manual layer-role map for hierarchical adapters, e.g. 0:local_prompt,2:prompt,6:prompt_global')
parser.add_argument('--freeze_backbone_epochs', type=int, default=20,
                    help='stage-1 epochs that train only adapters and task head')
parser.add_argument('--partial_unfreeze_epochs', type=int, default=40,
                    help='stage-2 epochs that unfreeze the last K backbone blocks')
parser.add_argument('--partial_unfreeze_last_k', type=int, default=4,
                    help='number of backbone blocks to unfreeze during stage 2')
parser.add_argument('--lambda_adapter', type=float, default=0.0,
                    help='regularization weight applied to adapter activations')
parser.add_argument('--use_condition_consistency', type=int, default=0,
                    help='enable local condition-consistency regularization during training')
parser.add_argument('--condition_consistency_weight', type=float, default=0.0,
                    help='global weight for local condition-consistency regularization')
parser.add_argument('--condition_consistency_noise_scale', type=float, default=0.02,
                    help='relative Gaussian perturbation scale applied to case conditions')
parser.add_argument('--condition_consistency_target', type=str, default='latent',
                    help='consistency target. select from [latent, output, both]')
parser.add_argument('--condition_consistency_warmup', type=int, default=20,
                    help='warmup epochs before fully enabling condition consistency')
parser.add_argument('--condition_consistency_detach_ref', type=int, default=1,
                    help='detach the baseline branch when computing consistency targets')
parser.add_argument('--use_retrieval_prior', type=int, default=0,
                    help='enable geometry retrieval prior that biases cond or prompt')
parser.add_argument('--retrieval_index_path', type=str, default='',
                    help='optional path to a cached retrieval index')
parser.add_argument('--retrieval_topk', type=int, default=1,
                    help='top-k retrieved demo cases used by retrieval enhancement')
parser.add_argument('--retrieval_embed', type=str, default='geom_stat',
                    help='retrieval embedding type. select from [geom_stat, frozen_hidden]')
parser.add_argument('--retrieval_fuse', type=str, default='cond_bias',
                    help='retrieval prior fusion type. select from [cond_bias, v_bias]')
parser.add_argument('--retrieval_alpha', type=float, default=0.5,
                    help='blend weight for retrieval prior')
parser.add_argument('--retrieval_temperature', type=float, default=0.1,
                    help='softmax temperature for retrieval weighting')
parser.add_argument('--retrieval_pairwise_bins', type=int, default=8,
                    help='number of pairwise-distance bins for geom_stat retrieval embeddings')
parser.add_argument('--retrieval_hidden_batch_size', type=int, default=1,
                    help='case batch size when building frozen_hidden retrieval embeddings')
parser.add_argument('--use_retrieval_adapter', type=int, default=0,
                    help='enable retrieval demo-token cross-attention inside Transolver')
parser.add_argument('--retrieval_adapter_mode', type=str, default='point_hidden',
                    help='retrieval adapter mode. select from [point_hidden]')
parser.add_argument('--retrieval_adapter_dim', type=int, default=256,
                    help='hidden size inside retrieval adapter')
parser.add_argument('--retrieval_adapter_heads', type=int, default=8,
                    help='number of attention heads in retrieval adapter')
parser.add_argument('--retrieval_adapter_zero_init', type=int, default=1,
                    help='zero-initialize retrieval adapter gate')
parser.add_argument('--use_output_residual', type=int, default=0,
                    help='enable a zero-init downstream output residual head')
parser.add_argument('--output_residual_hidden', type=int, default=128,
                    help='hidden width of the zero-init output residual head')
parser.add_argument('--lambda_output_residual', type=float, default=0.0,
                    help='L2 regularization weight on the residual head output')
parser.add_argument('--use_intermediate_base_head', type=int, default=0,
                    help='enable a supervised prediction head at an intermediate backbone layer')
parser.add_argument('--intermediate_base_layer', type=int, default=4,
                    help='hidden block index used for the intermediate base head')
parser.add_argument('--intermediate_base_hidden', type=int, default=128,
                    help='hidden width of the intermediate base head')
parser.add_argument('--intermediate_base_detach', type=int, default=1,
                    help='detach the base prediction before adding it to the final output when set to 1')
parser.add_argument('--intermediate_base_mode', type=str, default='additive',
                    choices=['additive', 'auxiliary', 'residual', 'gated_residual'],
                    help='use the base head as legacy additive fusion, train-only auxiliary supervision, or an explicit base/residual decomposition')
parser.add_argument('--intermediate_base_target', type=str, default='label',
                    choices=['label', 'knn_smooth'],
                    help='supervision target for the base head')
parser.add_argument('--intermediate_base_zero_init', type=int, default=0,
                    help='zero-initialize the base output projection so residual modes start from the pretrained backbone')
parser.add_argument('--intermediate_base_extra_layers', type=str, default='',
                    help='optional comma-separated additional block indices for train-only auxiliary heads')
parser.add_argument('--intermediate_base_extra_target', type=str, default='label',
                    choices=['label', 'knn_smooth'],
                    help='supervision target shared by additional auxiliary heads')
parser.add_argument('--intermediate_base_extra_weight', type=float, default=0.0,
                    help='total supervision weight distributed across additional auxiliary heads')
parser.add_argument('--use_intermediate_hotspot_aux', type=int, default=0,
                    help='add a train-only head that predicts the label minus its KNN-smoothed field')
parser.add_argument('--lambda_intermediate_hotspot', type=float, default=0.0,
                    help='supervision weight for the train-only hotspot residual head')
parser.add_argument('--intermediate_base_schedule', type=str, default='constant',
                    choices=['constant', 'cosine_decay'],
                    help='epoch schedule applied to all intermediate auxiliary losses')
parser.add_argument('--intermediate_base_decay_start', type=int, default=150,
                    help='first epoch of cosine auxiliary-loss decay to zero')
parser.add_argument('--lambda_intermediate_base', type=float, default=0.0,
                    help='supervision weight on the intermediate base prediction')
parser.add_argument('--lambda_intermediate_residual', type=float, default=0.0,
                    help='supervision weight on the backbone residual prediction when using a smooth base target')
parser.add_argument('--use_ema', type=int, default=0,
                    help='average trainable prediction-module parameters late in training')
parser.add_argument('--ema_decay', type=float, default=0.999,
                    help='exponential moving average decay')
parser.add_argument('--ema_start_epoch', type=int, default=150,
                    help='first epoch included in exponential moving averaging')
parser.add_argument('--hodge_projector_mode', type=str, default='off',
                    help='Hodge projector mode. select from [off, eval_only, train_eval]')
parser.add_argument('--hodge_anchor_count', type=int, default=128,
                    help='number of anchors used by the coarse Hodge projector')
parser.add_argument('--hodge_graph_k', type=int, default=8,
                    help='graph neighborhood size for the Hodge Laplacian')
parser.add_argument('--hodge_support_k', type=int, default=12,
                    help='neighbor count for local least-squares differential operators')
parser.add_argument('--hodge_interp_k', type=int, default=4,
                    help='anchor count used to interpolate grad psi back to all points')
parser.add_argument('--hodge_bc_weight', type=float, default=1.0,
                    help='weight for the wall Neumann constraint in the Hodge solve')
parser.add_argument('--hodge_gauge_weight', type=float, default=1e-4,
                    help='weight for the zero-mean gauge condition in the Hodge solve')
parser.add_argument('--hodge_div_penalty', type=float, default=0.0,
                    help='extra divergence penalty applied to projected velocity during training')
parser.add_argument('--hodge_surface_eps', type=float, default=1e-6,
                    help='surface-point threshold applied to the sdf channel')
parser.add_argument('--use_weak_form', type=int, default=0,
                    help='enable weak-form regularization during fine-tuning')
parser.add_argument('--weak_form_mode', type=str, default='continuity',
                    help='weak-form mode. select from [continuity, continuity_momentum]')
parser.add_argument('--weak_form_weight', type=float, default=0.0,
                    help='global weight for weak-form regularization')
parser.add_argument('--weak_form_k', type=int, default=8,
                    help='kNN size for local differential operators in weak-form regularization')
parser.add_argument('--weak_form_subsample', type=int, default=512,
                    help='subsample size for weak-form regularization on each point cloud')
parser.add_argument('--weak_form_sigma', type=float, default=0.0,
                    help='Gaussian kernel width for weak-form regularization, <=0 means adaptive local sigma')
parser.add_argument('--weak_form_nu', type=float, default=1e-3,
                    help='diffusion coefficient used by momentum weak-form residual')
parser.add_argument('--weak_form_momentum_weight', type=float, default=1.0,
                    help='relative weight of momentum residual inside weak-form loss')
parser.add_argument('--weak_form_momentum_warmup', type=int, default=30,
                    help='warmup epochs before fully enabling momentum residual')
parser.add_argument('--weak_form_momentum_normalize', type=int, default=1,
                    help='normalize momentum residual terms by running per-batch magnitudes')
parser.add_argument('--weak_form_volume_only', type=int, default=1,
                    help='compute weak-form residual only on volume points when sdf is available')
parser.add_argument('--weak_form_surface_eps', type=float, default=1e-6,
                    help='surface threshold on sdf used by weak-form volume-only masking')
parser.add_argument('--use_dtchull_physics', type=int, default=0,
                    help='enable DTCHull-specific wall/global physics regularization during fine-tuning')
parser.add_argument('--dtchull_wall_weight', type=float, default=5e-3,
                    help='weight of the no-penetration wall regularizer on DTCHull')
parser.add_argument('--dtchull_global_weight', type=float, default=1e-3,
                    help='weight of the coarse global proxy regularizer on DTCHull')
parser.add_argument('--dtchull_surface_eps', type=float, default=1e-6,
                    help='surface threshold on sdf used by the DTCHull wall regularizer')
parser.add_argument('--dtchull_global_min_points', type=int, default=32,
                    help='minimum number of points required to activate each DTCHull global proxy term')
parser.add_argument('--dtchull_physics_warmup', type=int, default=20,
                    help='warmup epochs before fully enabling the DTCHull physics regularizer')
parser.add_argument('--use_light_physics', type=int, default=0,
                    help='enable lightweight physics-guided finetuning with adaptive DWA weights')
parser.add_argument('--light_phys_lambda_max', type=float, default=1e-2,
                    help='maximum outer weight λ(t) for lightweight physics losses')
parser.add_argument('--light_phys_warmup_epochs', type=int, default=20,
                    help='warmup epochs for the outer lightweight physics ramp λ(t)')
parser.add_argument('--light_phys_dwa_beta', type=float, default=0.9,
                    help='EMA decay used by lightweight-physics DWA')
parser.add_argument('--light_phys_dwa_temperature', type=float, default=2.0,
                    help='temperature used by lightweight-physics DWA')
parser.add_argument('--light_phys_match_target_ratio', type=float, default=1.0,
                    help='target ratio between each weighted physics term and the supervised loss')
parser.add_argument('--light_phys_match_min_scale', type=float, default=1e-3,
                    help='minimum effective coefficient used by lightweight physics magnitude matching')
parser.add_argument('--light_phys_match_max_scale', type=float, default=1e4,
                    help='maximum effective coefficient used by lightweight physics magnitude matching')
parser.add_argument('--light_phys_match_with_lambda', type=int, default=1,
                    help='match weighted physics terms against supervised loss after accounting for λ(t)')
parser.add_argument('--light_phys_k', type=int, default=8,
                    help='kNN size used by lightweight-physics point-cloud operators')
parser.add_argument('--light_phys_candidate_size', type=int, default=4096,
                    help='candidate pool size used by lightweight residual sampling')
parser.add_argument('--light_phys_collocation_size', type=int, default=1024,
                    help='selected collocation size used by lightweight residual sampling')
parser.add_argument('--light_phys_sigma', type=float, default=0.0,
                    help='Gaussian kernel width for lightweight-physics operators, <=0 means adaptive local sigma')
parser.add_argument('--light_phys_surface_eps', type=float, default=1e-6,
                    help='surface threshold used by lightweight fluid physics masks')
parser.add_argument('--light_phys_farfield_margin_ratio', type=float, default=0.08,
                    help='relative boundary margin used to define lightweight far-field points')
parser.add_argument('--light_phys_inflow_speed', type=float, default=0.3,
                    help='inflow speed magnitude used by lightweight fluid far-field anchors')
parser.add_argument('--light_phys_wake_quantile', type=float, default=0.8,
                    help='x-quantile used to define lightweight wake/stern buckets')
parser.add_argument('--light_phys_flux_sections', type=int, default=4,
                    help='number of x-sections used by the lightweight flux consistency loss')
parser.add_argument('--light_phys_high_ratio', type=float, default=0.7,
                    help='fraction of high-score samples selected by lightweight residual sampling')
parser.add_argument('--light_phys_random_ratio', type=float, default=0.3,
                    help='fraction of random samples mixed into lightweight residual sampling')
parser.add_argument('--light_phys_residual_power', type=float, default=1.0,
                    help='sampling-probability power applied to lightweight residual scores')
parser.add_argument('--light_phys_score_pde_weight', type=float, default=1.0,
                    help='coefficient of PDE residual in lightweight sampling scores')
parser.add_argument('--light_phys_score_bc_weight', type=float, default=1.0,
                    help='coefficient of boundary residual in lightweight sampling scores')
parser.add_argument('--light_phys_score_sup_weight', type=float, default=0.5,
                    help='coefficient of supervised error in lightweight sampling scores')
parser.add_argument('--light_phys_score_grad_weight', type=float, default=0.5,
                    help='coefficient of surface gradient magnitude in lightweight surface sampling scores')
parser.add_argument('--light_phys_surface_symmetry_target', type=str, default='auto',
                    help='surface symmetry target. select from [auto, output, latent]')
parser.add_argument('--light_phys_surface_integral_mode', type=str, default='auto',
                    help='surface integral proxy mode. select from [auto, force, channels]')
parser.add_argument('--light_phys_hotspot_quantile', type=float, default=0.9,
                    help='hotspot quantile used by lightweight crash loss')
parser.add_argument('--light_phys_crash_hard_ratio', type=float, default=0.5,
                    help='fraction of hard crash points emphasized by lightweight hotspot loss')
parser.add_argument('--light_phys_hotspot_boost', type=float, default=2.0,
                    help='reserved hotspot boost hyperparameter for lightweight crash loss')
parser.add_argument('--light_phys_nonneg_floor', type=float, default=0.0,
                    help='minimum allowed stress used by lightweight crash non-negative constraint')
parser.add_argument('--use_dtchull_full_physics', type=int, default=0,
                    help='enable strict DTCHull full-physics fine-tuning with latent state z=[p,u,alpha,k,omega]')
parser.add_argument('--dtchull_full_k', type=int, default=8,
                    help='kNN size for DTCHull full-physics point-cloud operators')
parser.add_argument('--dtchull_full_subsample', type=int, default=1024,
                    help='subsample size for DTCHull full-physics residual evaluation')
parser.add_argument('--dtchull_full_sigma', type=float, default=0.0,
                    help='Gaussian kernel width for DTCHull full-physics operators, <=0 means adaptive local sigma')
parser.add_argument('--dtchull_full_continuity_weight', type=float, default=1e-3,
                    help='weight of the DTCHull full-physics continuity residual')
parser.add_argument('--dtchull_full_alpha_transport_weight', type=float, default=1e-3,
                    help='weight of the DTCHull full-physics phase transport residual')
parser.add_argument('--dtchull_full_momentum_weight', type=float, default=1e-4,
                    help='weight of the DTCHull full-physics momentum residual')
parser.add_argument('--dtchull_full_komega_weight', type=float, default=1e-4,
                    help='weight of the DTCHull full-physics k-omega closure residual')
parser.add_argument('--dtchull_full_bc_weight', type=float, default=1e-2,
                    help='weight of the DTCHull full-physics hull boundary condition loss')
parser.add_argument('--dtchull_full_farfield_weight', type=float, default=1e-3,
                    help='weight of the DTCHull full-physics far-field condition loss')
parser.add_argument('--dtchull_full_freesurface_weight', type=float, default=1e-3,
                    help='weight of the DTCHull full-physics free-surface anchor loss')
parser.add_argument('--dtchull_full_farfield_margin_ratio', type=float, default=0.08,
                    help='relative boundary margin used to define DTCHull far-field points')
parser.add_argument('--dtchull_full_interface_band', type=float, default=0.08,
                    help='interface band width around the DTCHull waterline used by the free-surface term')
parser.add_argument('--dtchull_full_inflow_speed', type=float, default=0.3,
                    help='freestream speed magnitude used by the DTCHull far-field anchor')
parser.add_argument('--dtchull_full_rho_water', type=float, default=1.0,
                    help='water density used by the DTCHull two-phase mixture model')
parser.add_argument('--dtchull_full_rho_air', type=float, default=1.225e-3,
                    help='air density used by the DTCHull two-phase mixture model')
parser.add_argument('--dtchull_full_mu_water', type=float, default=1e-2,
                    help='water viscosity used by the DTCHull two-phase mixture model')
parser.add_argument('--dtchull_full_mu_air', type=float, default=1.8e-4,
                    help='air viscosity used by the DTCHull two-phase mixture model')
parser.add_argument('--dtchull_full_gravity', type=float, default=1e-2,
                    help='gravity magnitude used by the DTCHull momentum residual')
parser.add_argument('--dtchull_full_mu_t_max', type=float, default=5.0,
                    help='upper bound on turbulent viscosity in DTCHull full-physics mode')
parser.add_argument('--dtchull_full_physics_warmup', type=int, default=20,
                    help='warmup epochs before fully enabling the DTCHull full-physics loss')
parser.add_argument('--use_nasa_full_physics', type=int, default=0,
                    help='enable strict NASA narrow-band full-physics fine-tuning with z=[rho,u,p,T,k,omega]')
parser.add_argument('--nasa_full_band_offsets', type=str, default='0.0,0.01,0.02',
                    help='comma-separated normal offsets used to build the NASA narrow band')
parser.add_argument('--nasa_full_k', type=int, default=8,
                    help='kNN size for NASA full-physics point-cloud operators')
parser.add_argument('--nasa_full_subsample', type=int, default=4096,
                    help='subsample size for NASA full-physics residual evaluation')
parser.add_argument('--nasa_full_sigma', type=float, default=0.0,
                    help='Gaussian kernel width for NASA full-physics operators, <=0 means adaptive local sigma')
parser.add_argument('--nasa_full_continuity_weight', type=float, default=1e-3,
                    help='weight of the NASA full-physics continuity residual')
parser.add_argument('--nasa_full_momentum_weight', type=float, default=1e-4,
                    help='weight of the NASA full-physics momentum residual')
parser.add_argument('--nasa_full_energy_weight', type=float, default=1e-4,
                    help='weight of the NASA full-physics energy residual')
parser.add_argument('--nasa_full_eos_weight', type=float, default=1e-4,
                    help='weight of the NASA full-physics EOS residual')
parser.add_argument('--nasa_full_wall_weight', type=float, default=1e-2,
                    help='weight of the NASA full-physics wall boundary condition')
parser.add_argument('--nasa_full_farfield_weight', type=float, default=1e-3,
                    help='weight of the NASA full-physics far-field anchor')
parser.add_argument('--nasa_full_entropy_weight', type=float, default=1e-4,
                    help='weight of the NASA full-physics entropy/shock consistency term')
parser.add_argument('--nasa_full_farfield_margin_ratio', type=float, default=0.08,
                    help='relative boundary margin used to define NASA far-field points')
parser.add_argument('--nasa_full_gamma', type=float, default=1.4,
                    help='specific heat ratio used by NASA full-physics mode')
parser.add_argument('--nasa_full_gas_constant', type=float, default=1.0,
                    help='gas constant used by NASA full-physics mode')
parser.add_argument('--nasa_full_mu_laminar', type=float, default=1e-3,
                    help='laminar viscosity used by NASA full-physics mode')
parser.add_argument('--nasa_full_prandtl', type=float, default=0.72,
                    help='Prandtl number used by NASA full-physics mode')
parser.add_argument('--nasa_full_rho_inf', type=float, default=1.0,
                    help='far-field density used by NASA full-physics mode')
parser.add_argument('--nasa_full_temp_inf', type=float, default=1.0,
                    help='far-field temperature used by NASA full-physics mode')
parser.add_argument('--nasa_full_p_inf', type=float, default=0.0,
                    help='far-field pressure reference used by NASA full-physics mode')
parser.add_argument('--nasa_full_freestream_speed_scale', type=float, default=1.0,
                    help='freestream speed scale multiplied by Mach in NASA full-physics mode')
parser.add_argument('--nasa_full_physics_warmup', type=int, default=20,
                    help='warmup epochs before fully enabling the NASA full-physics loss')
parser.add_argument('--use_aircraft_full_physics', type=int, default=0,
                    help='enable strict AirCraft narrow-band full-physics fine-tuning')
parser.add_argument('--aircraft_full_observation_mode', type=str, default='identity6',
                    help='AirCraft full-physics observation projection. select from [identity6, force_moment6]')
parser.add_argument('--aircraft_full_band_offsets', type=str, default='0.0,0.01,0.02',
                    help='comma-separated normal offsets used to build the AirCraft narrow band')
parser.add_argument('--aircraft_full_k', type=int, default=8,
                    help='kNN size for AirCraft full-physics point-cloud operators')
parser.add_argument('--aircraft_full_subsample', type=int, default=4096,
                    help='subsample size for AirCraft full-physics residual evaluation')
parser.add_argument('--aircraft_full_sigma', type=float, default=0.0,
                    help='Gaussian kernel width for AirCraft full-physics operators, <=0 means adaptive local sigma')
parser.add_argument('--aircraft_full_continuity_weight', type=float, default=1e-3,
                    help='weight of the AirCraft full-physics continuity residual')
parser.add_argument('--aircraft_full_momentum_weight', type=float, default=1e-4,
                    help='weight of the AirCraft full-physics momentum residual')
parser.add_argument('--aircraft_full_energy_weight', type=float, default=1e-4,
                    help='weight of the AirCraft full-physics energy residual')
parser.add_argument('--aircraft_full_eos_weight', type=float, default=1e-4,
                    help='weight of the AirCraft full-physics EOS residual')
parser.add_argument('--aircraft_full_wall_weight', type=float, default=1e-2,
                    help='weight of the AirCraft full-physics wall boundary condition')
parser.add_argument('--aircraft_full_farfield_weight', type=float, default=1e-3,
                    help='weight of the AirCraft full-physics far-field anchor')
parser.add_argument('--aircraft_full_farfield_margin_ratio', type=float, default=0.08,
                    help='relative boundary margin used to define AirCraft far-field points')
parser.add_argument('--aircraft_full_gamma', type=float, default=1.4,
                    help='specific heat ratio used by AirCraft full-physics mode')
parser.add_argument('--aircraft_full_gas_constant', type=float, default=1.0,
                    help='gas constant used by AirCraft full-physics mode')
parser.add_argument('--aircraft_full_mu_laminar', type=float, default=1e-3,
                    help='laminar viscosity used by AirCraft full-physics mode')
parser.add_argument('--aircraft_full_prandtl', type=float, default=0.72,
                    help='Prandtl number used by AirCraft full-physics mode')
parser.add_argument('--aircraft_full_rho_inf', type=float, default=1.0,
                    help='far-field density used by AirCraft full-physics mode')
parser.add_argument('--aircraft_full_temp_inf', type=float, default=1.0,
                    help='far-field temperature used by AirCraft full-physics mode')
parser.add_argument('--aircraft_full_p_inf', type=float, default=0.0,
                    help='far-field pressure reference used by AirCraft full-physics mode')
parser.add_argument('--aircraft_full_freestream_speed_scale', type=float, default=1.0,
                    help='freestream speed scale multiplied by Mach in AirCraft full-physics mode')
parser.add_argument('--aircraft_full_physics_warmup', type=int, default=20,
                    help='warmup epochs before fully enabling the AirCraft full-physics loss')
parser.add_argument('--use_crash_full_physics', type=int, default=0,
                    help='enable strict Crash time-conditioned full-physics fine-tuning')
parser.add_argument('--crash_full_steps', type=int, default=8,
                    help='number of time steps used by the Crash full-physics latent state')
parser.add_argument('--crash_full_k', type=int, default=8,
                    help='kNN size for Crash full-physics point-cloud operators')
parser.add_argument('--crash_full_subsample', type=int, default=4096,
                    help='subsample size for Crash full-physics residual evaluation')
parser.add_argument('--crash_full_sigma', type=float, default=0.0,
                    help='Gaussian kernel width for Crash full-physics operators, <=0 means adaptive local sigma')
parser.add_argument('--crash_full_kinematic_weight', type=float, default=1e-3,
                    help='weight of the Crash full-physics kinematic consistency term')
parser.add_argument('--crash_full_momentum_weight', type=float, default=1e-4,
                    help='weight of the Crash full-physics momentum surrogate')
parser.add_argument('--crash_full_constitutive_weight', type=float, default=1e-4,
                    help='weight of the Crash full-physics constitutive consistency term')
parser.add_argument('--crash_full_init_weight', type=float, default=1e-3,
                    help='weight of the Crash full-physics initial impact anchor')
parser.add_argument('--crash_full_contact_weight', type=float, default=1e-3,
                    help='weight of the Crash full-physics contact proxy')
parser.add_argument('--crash_full_rho', type=float, default=1.0,
                    help='density used by Crash full-physics mode')
parser.add_argument('--crash_full_youngs_modulus', type=float, default=1.0,
                    help='Young modulus used by Crash full-physics mode')
parser.add_argument('--crash_full_impact_speed', type=float, default=0.5,
                    help='impact speed scale used by Crash full-physics mode')
parser.add_argument('--crash_full_softmax_beta', type=float, default=20.0,
                    help='softmax temperature used when projecting Tmax in Crash full-physics mode')
parser.add_argument('--crash_full_contact_front_quantile', type=float, default=0.9,
                    help='front-region quantile used by the Crash contact proxy')
parser.add_argument('--crash_full_physics_warmup', type=int, default=20,
                    help='warmup epochs before fully enabling the Crash full-physics loss')
## models
parser.add_argument('--model', type=str, default='Transolver')
parser.add_argument('--n_hidden', type=int, default=64, help='hidden dim')
parser.add_argument('--n_layers', type=int, default=3, help='layers')
parser.add_argument('--n_heads', type=int, default=4, help='number of heads')
parser.add_argument('--act', type=str, default='gelu')
parser.add_argument('--mlp_ratio', type=int, default=1, help='mlp ratio for feedforward layers')
parser.add_argument('--dropout', type=float, default=0.0, help='dropout')
parser.add_argument('--checkpoint', type=int, default=0, help='using gradient checkpoint or not')

## model specific configuration
parser.add_argument('--slice_num', type=int, default=32, help='number of physical states for Transolver')

## eval
parser.add_argument('--eval', type=int, default=0, help='evaluation or not')
parser.add_argument('--save_name', type=str, default='Transolver_check', help='name of folders')
parser.add_argument('--vis_num', type=int, default=10, help='number of visualization cases')
parser.add_argument('--vis_bound', type=int, nargs='+', default=None, help='size of region for visualization, in list')

## finetune
parser.add_argument('--finetune', type=int, default=0, help='finetune or not')
parser.add_argument('--finetune_name', type=str, default='Transolver_check', help='name of folders')
parser.add_argument('--init_checkpoint_name', type=str, default='',
                    help='optional downstream checkpoint used to initialize the full fine-tuning state before training')
parser.add_argument('--load_name', type=str, default='',
                    help='optional checkpoint name to load during evaluation')

args = parser.parse_args()
eval = args.eval
save_name = args.save_name

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

def main():
    set_random_seed(args.seed)

    if args.task == 'GeoPT_finetune':
        from exp.GeoPT_finetune import Exp_Steady
        exp = Exp_Steady(args)
    elif args.task == 'steady_cond':
        from exp.steady_cond import Exp_Steady
        exp = Exp_Steady(args)
    else:
        raise ValueError('task not supported')

    if eval:
        exp.test()
        exp.test_full_mesh()
    else:
        exp.train()
        exp.test()
        exp.test_full_mesh()

if __name__ == "__main__":
    main()

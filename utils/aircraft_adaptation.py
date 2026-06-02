import numpy as np
import torch
import torch.nn.functional as F


def apply_aircraft_surface_scalar(x, mode='none', scale=1.0):
    if mode == 'none':
        return x
    if mode != 'streamwise':
        raise ValueError(f"Unsupported aircraft_surface_scalar: {mode}")

    x = x.copy()
    streamwise = x[:, 0]
    span = streamwise.max() - streamwise.min()
    if span <= 1e-8:
        x[:, 3] = 0.0
    else:
        x[:, 3] = scale * (2.0 * (streamwise - streamwise.min()) / span - 1.0)
    return x


def craft_prompt_extra(x, freestream, mach_scaled, mode='legacy', incidence_scale=0.25):
    if mode == 'legacy':
        return mach_scaled

    if mode != 'surface_aware':
        raise ValueError(f"Unsupported craft_prompt_mode: {mode}")

    if x.shape[-1] < 7:
        return mach_scaled

    normals = F.normalize(x[:, :, 4:7], dim=-1, eps=1e-6)
    incidence = torch.sum(freestream * normals, dim=-1, keepdim=True)
    return mach_scaled + incidence_scale * incidence

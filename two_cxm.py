import numpy as np
import torch
import torch.nn.functional as F


def gamma_func(K, alpha, beta, time):

    gamma = (K * (time) ** alpha) * np.exp(-(time) / beta)
    return gamma


def phys_params_to_tt_params_torch(params):

    fp, vp, ve, ps = params.unbind(dim=-1)
    tb = vp / fp
    tp = vp / (ps + fp)
    te = ve / ps

    return tb, tp, te


def tt_params_to_model_params_torch(tb, tp, te):

    k_m = 0.5 * (
        1.0 / tp
        + 1.0 / te
        - torch.sqrt((1.0 / tp + 1.0 / te) ** 2 - 4.0 * (1.0 / tb) * (1.0 / te))
    )
    k_p = 0.5 * (
        1.0 / tp
        + 1.0 / te
        + torch.sqrt((1.0 / tp + 1.0 / te) ** 2 - 4.0 * (1.0 / tb) * (1.0 / te))
    )
    d = k_p - k_m
    e = (k_p - 1.0 / tb) / d

    return d, e, k_m


# Tensor-based function for 2CXM model used in PINN loss
def two_cxm_torch(
    parameters: torch.Tensor, time: torch.Tensor, aif: torch.Tensor, dt: float
) -> torch.Tensor:
    """
    parameters: [N, 4] → Fp, vp, ve, PS
    time: [T] → shared time vector
    aif: [T] or [1,1,T]
    dt: scalar (seconds per time point)
    returns: [N, 1, T] → modeled tissue curves
    """
    device = time.device
    parameters = parameters.to(device)
    N, T = parameters.shape[0], time.shape[-1]

    tb, tp, te = phys_params_to_tt_params_torch(parameters)
    d, e, km = tt_params_to_model_params_torch(tb, tp, te)

    time = time.clone().detach().to(device).reshape(1, 1, -1)
    aif = aif.clone().detach().to(device).reshape(1, 1, -1)

    exp1 = torch.exp(-km[..., None] * time)  # [N,1,T]
    exp2 = torch.exp(-(km[..., None] + d[..., None]) * time)  # [N,1,T]

    aif = torch.flip(aif, dims=[-1])
    # Batched convolution
    conv1 = F.conv1d(exp1, aif, padding=T - 1)
    conv2 = F.conv1d(exp2, aif, padding=T - 1)

    # Unshifted convolution
    conv_full = (
        parameters[..., 0][:, :, None]
        * dt
        * (e[:, :, None] * conv1 + (1 - e[:, :, None]) * conv2)[..., :T]
    )  # [N,1,T]

    return conv_full

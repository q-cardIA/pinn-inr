import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

# Dictionary grid used to initialise the fit (Fp, vp, ve, PS)
FP_GRID = np.linspace(0.01, 3.0, 20)
VP_GRID = np.linspace(0.03, 0.2, 10)
VE_GRID = np.linspace(0.10, 0.65, 25)
PS_GRID = np.linspace(0.4, 1.8, 12)

# L-BFGS-B bounds (Fp, vp, ve, PS)
BOUNDS = [(0, None), (0, 0.2), (0.10, 0.65), (0.4, 2.0)]


def two_cxm_numpy(Fp, vp, ve, PS, time, aif, dt):
    """Numpy 2CXM convolution — mirrors two_cxm_torch but uses physical time axis."""
    eps = 1e-9
    Fp = max(float(Fp), eps)
    vp = max(float(vp), eps)
    ve = max(float(ve), eps)
    PS = max(float(PS), eps)

    tb = vp / Fp
    tp = vp / (PS + Fp)
    te = ve / PS

    disc = (1.0 / tp + 1.0 / te) ** 2 - 4.0 / (tb * te)
    if disc < 0.0:
        return np.zeros(len(time))

    sqrt_disc = np.sqrt(disc)
    k_m = 0.5 * (1.0 / tp + 1.0 / te - sqrt_disc)
    k_p = 0.5 * (1.0 / tp + 1.0 / te + sqrt_disc)
    d = k_p - k_m
    if d < eps:
        return np.zeros(len(time))

    e = (k_p - 1.0 / tb) / d

    T = len(time)
    exp1 = np.exp(-k_m * time)
    exp2 = np.exp(-(k_m + d) * time)

    # Causal discrete convolution: C[t] = dt * sum_{s<=t} h[t-s] * aif[s]
    conv1 = np.convolve(exp1, aif)[:T]
    conv2 = np.convolve(exp2, aif)[:T]

    ct = Fp * dt * (e * conv1 + (1.0 - e) * conv2)
    return np.clip(ct, 0.0, None)


def build_dictionary(aif, time, dt):
    """2CXM curves for every combination of the initialisation grid.

    Returns:
        dict_params: [K, 4] (Fp, vp, ve, PS)
        dict_curves: [K, T]
    """
    grids = np.meshgrid(FP_GRID, VP_GRID, VE_GRID, PS_GRID, indexing="ij")
    dict_params = np.stack([g.ravel() for g in grids], axis=-1)
    dict_curves = np.stack(
        [two_cxm_numpy(*p, time, aif, dt) for p in dict_params], axis=0
    )
    return dict_params, dict_curves


def _sse(params, ct_meas, aif, time, dt):
    return np.sum((ct_meas - two_cxm_numpy(*params, time, aif, dt)) ** 2)


def fit_pixel(ct_meas, aif, time, dt, p0):
    """L-BFGS-B fit of the 2CXM to a single pixel time series.

    Returns (params [Fp, vp, ve, PS], fitted_curve).
    """
    res = minimize(
        _sse,
        p0,
        args=(ct_meas, aif, time, dt),
        tol=1e-6,
        method="L-BFGS-B",
        bounds=BOUNDS,
    )
    return res.x, two_cxm_numpy(*res.x, time, aif, dt)


def fit_slice(myo_curves, mask, aif, time, dt):
    """Pixel-wise NLLS fit over all masked pixels.

    Each pixel is initialised with the best match (lowest MSE) from a
    dictionary of 2CXM curves, then refined with L-BFGS-B.

    Args:
        myo_curves: [H, W, T] concentration array
        mask:       [H, W] binary mask
        aif:        [T] arterial input function
        time:       [T] time vector (same physical units as dt)
        dt:         scalar time-step

    Returns:
        params_map: [H, W, 4]  (Fp, vp, ve, PS); zeros for unmasked pixels
        fitted_map: [H, W, T]
    """
    H, W, T = myo_curves.shape
    params_map = np.zeros((H, W, 4), dtype=np.float64)
    fitted_map = np.zeros((H, W, T), dtype=np.float64)

    dict_params, dict_curves = build_dictionary(aif, time, dt)
    dict_sq = np.sum(dict_curves**2, axis=1)

    coords = np.argwhere(mask == 1)
    for ix, iy in tqdm(coords, desc="NLLS"):
        ct_meas = myo_curves[ix, iy, :]
        # MSE to every dictionary curve, up to a constant
        dist = dict_sq - 2.0 * dict_curves @ ct_meas
        p0 = dict_params[np.argmin(dist)]
        popt, fitted = fit_pixel(ct_meas, aif, time, dt, p0)
        params_map[ix, iy, :] = popt
        fitted_map[ix, iy, :] = fitted

    return params_map, fitted_map

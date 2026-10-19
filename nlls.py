import numpy as np
from scipy.optimize import curve_fit
from tqdm import tqdm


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


def fit_pixel(ct_meas, aif, time, dt):
    """NLLS fit of the 2CXM to a single pixel time series.

    Returns (params [Fp, vp, ve, PS], fitted_curve).
    On failure returns (nan array, zeros).
    """
    p0 = [1.0, 0.05, 0.2, 0.5]
    lb = [1e-4, 1e-4, 1e-4, 1e-4]
    ub = [10.0, 0.5, 1.0, 5.0]

    # curve_fit requires a callable f(xdata, *params); xdata is a dummy here
    # because two_cxm_numpy depends on the full time vector captured in closure.
    def _model(_, Fp, vp, ve, PS):
        return two_cxm_numpy(Fp, vp, ve, PS, time, aif, dt)

    try:
        popt, _ = curve_fit(
            _model,
            np.arange(len(ct_meas)),
            ct_meas,
            p0=p0,
            bounds=(lb, ub),
            maxfev=5000,
        )
        fitted = two_cxm_numpy(*popt, time, aif, dt)
        return np.asarray(popt, dtype=np.float64), fitted
    except (RuntimeError, ValueError):
        return np.full(4, np.nan), np.zeros_like(ct_meas)


def fit_slice(myo_curves, mask, aif, time, dt):
    """Pixel-wise NLLS fit over all masked pixels.

    Args:
        myo_curves: [H, W, T] concentration array
        mask:       [H, W] binary mask
        aif:        [T] arterial input function
        time:       [T] time vector (same physical units as dt)
        dt:         scalar time-step

    Returns:
        params_map: [H, W, 4]  (Fp, vp, ve, PS); zeros for failed/unmasked pixels
        fitted_map: [H, W, T]
    """
    H, W, T = myo_curves.shape
    params_map = np.zeros((H, W, 4), dtype=np.float64)
    fitted_map = np.zeros((H, W, T), dtype=np.float64)

    coords = np.argwhere(mask == 1)
    for ix, iy in tqdm(coords, desc="NLLS"):
        ct_meas = myo_curves[ix, iy, :]
        popt, fitted = fit_pixel(ct_meas, aif, time, dt)
        if not np.any(np.isnan(popt)):
            params_map[ix, iy, :] = popt
        fitted_map[ix, iy, :] = fitted

    return params_map, fitted_map

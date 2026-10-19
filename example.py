"""Run the PINN on a synthetic phantom.

This script shows the input format that train_pinn expects. To use your own
data, replace make_phantom() with a function that returns:

    myo_curves: [H, W, T] myocardial concentration curves (mmol/L)
    aif:        [T] arterial input function (mmol/L)
    aif_time:   [T] time points (min)
    mask:       [H, W] binary myocardium mask

Signal-to-concentration conversion, delay correction and segmentation must be
done before this step.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

import nlls
import train
import two_cxm


def make_phantom(H=40, W=40, noise_sd=0.01, seed=0):
    """Ring-shaped myocardium with a lesion from 12 to 4 o'clock."""
    rng = np.random.default_rng(seed)

    aif_time = np.arange(0, 2.0, 0.0167)[:-10]
    aif = two_cxm.gamma_func(10**3, 2.0, 0.1, aif_time)
    dt = float(aif_time[10] - aif_time[9])

    rr, cc = np.mgrid[:H, :W]
    cy, cx = (H - 1) / 2, (W - 1) / 2
    radius = np.hypot(rr - cy, cc - cx)
    mask = ((radius >= 10) & (radius <= 15)).astype(float)

    # Clockwise angle from 12 o'clock
    angles_cw = np.arctan2(cc - cx, -(rr - cy)) % (2 * np.pi)
    lesion = (mask == 1) & (angles_cw <= 2 * np.pi / 3)

    gt_normal = np.array([1.5, 0.08, 0.16, 1.0])  # Fp, vp, ve, PS
    gt_lesion = np.array([1.5 / 2, 0.08 / 1.5, 0.16 * 1.5, 1.0])
    gt_map = np.zeros((H, W, 4))
    gt_map[mask == 1] = gt_normal
    gt_map[lesion] = gt_lesion

    myo_curves = np.zeros((H, W, len(aif_time)))
    for ix, iy in np.argwhere(mask == 1):
        myo_curves[ix, iy] = nlls.two_cxm_numpy(
            *gt_map[ix, iy], aif_time, aif, dt
        )
    myo_curves += noise_sd * rng.standard_normal(myo_curves.shape) * mask[..., None]
    myo_curves = np.clip(myo_curves, 0.0, None)

    return myo_curves, aif, aif_time, mask, gt_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="override config")
    parser.add_argument("--nlls", action="store_true", help="also run NLLS baseline")
    args = parser.parse_args()

    config = train.load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
        config["training"]["start_params_epoch"] = min(
            config["training"].get("start_params_epoch", 500), args.epochs // 2
        )

    myo_curves, aif, aif_time, mask, gt_map = make_phantom()
    H, W, _ = myo_curves.shape

    model_aif, model_myo, model_params, total_losses, mean_params_history = (
        train.train_pinn(config, myo_curves, aif_time, aif, mask)
    )
    pinn_map = train.predict_param_maps(model_params, H, W)

    rows = [("GT", gt_map), ("PINN", pinn_map)]
    if args.nlls:
        dt = float(aif_time[10] - aif_time[9])
        nlls_map, _ = nlls.fit_slice(myo_curves, mask, aif, aif_time, dt)
        rows.append(("NLLS", nlls_map))

    param_names = ["Fp", "vp", "ve", "PS"]
    in_mask = mask == 1
    print(f"\n{'':6s}" + "".join(f"{p:>10s}" for p in param_names))
    for name, pmap in rows[1:]:
        nmse = [
            np.mean((pmap[in_mask, i] - gt_map[in_mask, i]) ** 2)
            / np.mean(gt_map[in_mask, i] ** 2)
            for i in range(4)
        ]
        print(f"{name:6s}" + "".join(f"{v:10.4f}" for v in nmse) + "  (NMSE)")

    clims = [(0, 2.5), (0, 0.2), (0, 0.4), (0, 2)]
    fig, axes = plt.subplots(len(rows), 4, figsize=(9, 2.3 * len(rows)))
    for r, (name, pmap) in enumerate(rows):
        for c, pname in enumerate(param_names):
            ax = axes[r, c]
            masked_p = np.ma.masked_where(mask == 0, pmap[..., c])
            im = ax.imshow(masked_p, cmap="CMRmap", vmin=clims[c][0], vmax=clims[c][1])
            ax.axis("off")
            if r == 0:
                ax.set_title(pname)
            if c == 0:
                ax.text(-0.1, 0.5, name, transform=ax.transAxes, rotation=90,
                        va="center", ha="right", fontweight="bold")
            fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.show()

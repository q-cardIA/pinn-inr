# Physics-Informed Implicit Neural Representations for Myocardial Perfusion MRI Quantification

[![arXiv](https://img.shields.io/badge/arXiv-2608.11282-b31b1b.svg)](https://arxiv.org/abs/2608.11282)

Code for the paper *Physics-Informed Implicit Neural Representations for
Improved Myocardial Perfusion MRI Quantification* (to appear in the STACOM 2026
proceedings).

This repository contains the PINN training code for spatio-temporal, pixel-wise
quantification of myocardial perfusion with the two-compartment exchange model
(2CXM).

The patient and simulation data used in the paper cannot be shared. Therefore,
this repository does not include data loading, signal-to-concentration
calibration or other preprocessing. It includes a synthetic phantom that shows
the expected input format.

## Method

Three SIREN networks are trained together:

| Network        | Input       | Output                        |
| -------------- | ----------- | ----------------------------- |
| `MLP_aif`      | t           | AIF concentration             |
| `MLP_myo`      | (t, x, y)   | myocardial concentration      |
| `MLP_params`   | (x, y)      | log of (Fp, vp, ve, PS)       |

The loss is the weighted sum of three terms:

- `loss_aif`: MSE between the AIF network and the measured AIF.
- `loss_myo`: MSE between the myocardium network and the measured curves.
- `loss_params`: MSE between the myocardium network and the 2CXM curve that
  the predicted parameters and the predicted AIF give.

The parameter network starts to train at `start_params_epoch`. The AIF and
myocardium networks are frozen after the fractions `stop_aif_epochs_w` and
`stop_myo_epochs_w` of the total epochs. All settings are in `config.yaml`.

## Files

- `train.py`: `train_pinn()` training loop and `predict_param_maps()`.
- `models.py`: SIREN networks.
- `two_cxm.py`: differentiable 2CXM forward model (PyTorch).
- `nlls.py`: pixel-wise non-linear least-squares 2CXM fit (baseline).
- `example.py`: synthetic phantom and an end-to-end run.
- `config.yaml`: training and network settings.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the synthetic example:

```bash
python example.py          # PINN only
python example.py --nlls   # PINN and NLLS baseline
```

To use your own data, call `train_pinn` with preprocessed data for one slice:

```python
import train

model_aif, model_myo, model_params, losses, history = train.train_pinn(
    "config.yaml",
    myo_curves,  # [H, W, T] myocardial concentration (mmol/L)
    aif_time,    # [T] time points (min), uniform sampling
    aif,         # [T] arterial input function (mmol/L)
    mask,        # [H, W] binary myocardium mask
)
param_maps = train.predict_param_maps(model_params, H, W)  # [H, W, 4]
```

Before you call `train_pinn`, you must:

1. Convert the signal to contrast agent concentration.
2. Correct the delay between the AIF and the myocardial curves.
3. Crop the image around the heart. Spatial coordinates are normalised to
   [0, 1] across the full `[H, W]` grid.

## Citation

If you use this code, please cite our paper:

```bibtex
@misc{tsepas2026physics,
  title         = {Physics-Informed Implicit Neural Representations for Improved Myocardial Perfusion {MRI} Quantification},
  author        = {Tsepas, Christos and Yan, Chang and Fuetterer, Maximilian and Kozerke, Sebastian and Scannell, Cian M.},
  year          = {2026},
  eprint        = {2608.11282},
  archivePrefix = {arXiv},
  primaryClass  = {eess.IV},
  note          = {To appear in STACOM 2026}
}
```

## License

MIT. See [LICENSE](LICENSE).

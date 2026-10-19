from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import models
import two_cxm

# Choose device
if torch.cuda.is_available():
    device = torch.device("cuda")  # Windows/Linux
elif torch.backends.mps.is_available():
    device = torch.device("mps")  # MacOS
else:
    device = torch.device("cpu")


def load_config(config_path):
    with Path(config_path).open() as f:
        return yaml.load(f, Loader=yaml.FullLoader)


# Function for training the PINN
def train_pinn(
    config,
    myo_curves,
    aif_time,
    aif,
    mask,
):
    """Fit the spatio-temporal PINN to one slice.

    Args:
        config:     dict (see config.yaml) or path to a YAML config file
        myo_curves: [H, W, T] myocardial concentration curves (mmol/L)
        aif_time:   [T] acquisition time points (min)
        aif:        [T] arterial input function (mmol/L)
        mask:       [H, W] binary myocardium mask (1 = myocardium)

    Returns:
        model_aif, model_myo, model_params, total_losses, mean_params_history
    """
    if not isinstance(config, dict):
        config = load_config(config)

    myo_curves = np.transpose(myo_curves, (2, 0, 1))  # (T, H, W)
    myo_curves = myo_curves[..., None]  # (T, H, W, 1)
    T, H, W, _ = myo_curves.shape
    x = np.linspace(0, 1, H).astype(np.float32)
    y = np.linspace(0, 1, W).astype(np.float32)
    t_norm = np.linspace(0, 2, T).astype(np.float32)  # Normalized time [0, 2]
    # Physical time (min) for the 2CXM kernel, consistent with dt
    t_tensor_phys = torch.tensor(aif_time, dtype=torch.float32).to(device)  # [T]

    # === AIF tensors ===
    t_tensor_aif = torch.tensor(t_norm.reshape(-1, 1), dtype=torch.float32).to(device)
    Y_tensor_aif = torch.tensor(aif.reshape(-1, 1), dtype=torch.float32).to(device)

    coords = np.argwhere(mask == 1)

    # Full spatio-temporal grid for Myo
    xx_grid, yy_grid = np.meshgrid(x, y, indexing="ij")  # [H, W]
    coords_params_full = np.stack([xx_grid, yy_grid], axis=-1)  # [H, W, 2]
    tt_grid, xx_grid_t, yy_grid_t = np.meshgrid(t_norm, x, y, indexing="ij")  # [T,H,W]
    coords_txy_full = np.stack([tt_grid, xx_grid_t, yy_grid_t], axis=-1)
    t_idx = np.repeat(np.arange(T)[:, None], coords.shape[0], axis=1)  # (T,N)
    x_idx = np.repeat(coords[:, 0][None, :], T, axis=0)  # (T,N)
    y_idx = np.repeat(coords[:, 1][None, :], T, axis=0)  # (T,N)

    coords_txy_masked = coords_txy_full[t_idx, x_idx, y_idx]  # (T,N,3)
    coords_txy_masked = coords_txy_masked.reshape(-1, 3)  # [T*N, 3]
    X_tensor_myo = torch.tensor(coords_txy_masked, dtype=torch.float32).to(device)

    curves = myo_curves[:, coords[:, 0], coords[:, 1]]  # [T, N, 1]
    N = curves.shape[1]
    intensities = curves.reshape(-1, 1)  # (N*T,1)

    Y_tensor_myo = torch.tensor(intensities, dtype=torch.float32).to(device)

    # Reshape X and Y to [N, T, 3] and [N, T, 1]
    X_grouped = X_tensor_myo.view(T, N, 3).permute(1, 0, 2)  # [N, T, 3]
    Y_grouped = Y_tensor_myo.view(T, N, 1).permute(1, 0, 2)  # [N, T, 1]

    dataset_myo = TensorDataset(X_grouped, Y_grouped)
    loader_myo = DataLoader(
        dataset_myo, batch_size=config["training"]["batch_size"], shuffle=True
    )

    # Initialise models
    model_aif = models.MLP_aif(
        config["network_architecture"]["aif"]["num_layers"],
        config["network_architecture"]["aif"]["dim_hidden"],
        dim_in=1,
        dim_out=1,
        w0=config["network_architecture"]["aif"]["w0"],
        w0_initial=config["network_architecture"]["aif"]["w0_initial"],
        final_activation=None,
    ).to(device)

    model_myo = models.MLP_myo(
        config["network_architecture"]["myo"]["num_layers"],
        config["network_architecture"]["myo"]["dim_hidden"],
        dim_in=3,
        dim_out=1,
        w0=config["network_architecture"]["myo"]["w0"],
        w0_initial=config["network_architecture"]["myo"]["w0_initial"],
        final_activation=nn.Softplus(),
    ).to(device)

    model_params = models.MLP_params(
        config["network_architecture"]["params"]["num_layers"],
        config["network_architecture"]["params"]["dim_hidden"],
        dim_in=2,
        dim_out=4,
        w0=config["network_architecture"]["params"]["w0"],
        w0_initial=config["network_architecture"]["params"]["w0_initial"],
        final_activation=None,
    ).to(device)

    optimizer_aif = optim.Adam(
        model_aif.parameters(), config["training"]["learning_rate"]
    )
    optimizer_myo = optim.Adam(
        model_myo.parameters(), config["training"]["learning_rate"]
    )
    optimizer_params = optim.Adam(
        model_params.parameters(), config["training"]["learning_rate"]
    )
    criterion = nn.MSELoss()
    dt = aif_time[10] - aif_time[9]

    xy_mask_coords = torch.tensor(
        coords_params_full[coords[:, 0], coords[:, 1]], dtype=torch.float32
    ).to(device)

    total_losses = []
    mean_params_history = []
    start_params_epoch = config["training"].get("start_params_epoch", 500)
    stop_epochs_aif = int(
        config["training"]["stop_aif_epochs_w"] * config["training"]["epochs"]
    )  # AIF stops after this
    stop_epochs_myo = int(
        config["training"]["stop_myo_epochs_w"] * config["training"]["epochs"]
    )  # MYO stops after this
    freeze_myo = False
    freeze_aif = False
    train_params = False
    for p in model_params.parameters():
        p.requires_grad = False
    model_params.eval()

    for epoch in tqdm(range(config["training"]["epochs"])):
        if (epoch >= start_params_epoch) and (not train_params):
            train_params = True
            for p in model_params.parameters():
                p.requires_grad = True
            model_params.train()
            print(f"PARAMS training started at epoch {epoch}")

        if (epoch >= stop_epochs_myo) and (not freeze_myo):
            freeze_myo = True
            for p in model_myo.parameters():
                p.requires_grad = False
            model_myo.eval()
            print(f"MYO frozen at epoch {epoch}")

        if (epoch >= stop_epochs_aif) and (not freeze_aif):
            freeze_aif = True
            for p in model_aif.parameters():
                p.requires_grad = False
            model_aif.eval()
            print(f"AIF frozen at epoch {epoch}")
        # ---- Modes ----
        if train_params:
            model_params.train()
        else:
            model_params.eval()

        if freeze_myo:
            model_myo.eval()
        else:
            model_myo.train()

        if freeze_aif:
            model_aif.eval()
        else:
            model_aif.train()
        total_epoch_loss = 0.0

        for X_myo_batch, Y_myo_batch in loader_myo:

            if train_params:
                optimizer_params.zero_grad()
            if not freeze_myo:
                optimizer_myo.zero_grad()
            if not freeze_aif:
                optimizer_aif.zero_grad()

            t_input = X_myo_batch[..., :1].reshape(-1, 1).to(device)  # [B*T, 1]
            xy_input = X_myo_batch[..., 1:].reshape(-1, 2).to(device)  # [B*T, 2]
            Y_myo_batch = Y_myo_batch.reshape(-1, 1).to(device)  # [B*T, 1]

            pred_myo = model_myo(t_input, xy_input)  # [B*T, 1]
            if freeze_myo:
                pred_myo = pred_myo.detach()
            loss_myo = criterion(pred_myo, Y_myo_batch)

            # ----- AIF -----
            pred_aif = model_aif(t_tensor_aif)
            if freeze_aif:
                pred_aif = (
                    pred_aif.detach()
                )  # detach and avoid gradients, do not create graphs for AIF
            loss_aif = criterion(Y_tensor_aif, pred_aif)

            # ----- Physics (2CXM) -----
            if train_params:
                xy_coords = X_myo_batch[:, 0, 1:].to(
                    device
                )  # [B, 2] use t=0 spatial coords
                params_pred = torch.exp(model_params(xy_coords).view(-1, 1, 4))
                convolved = two_cxm.two_cxm_torch(
                    params_pred, t_tensor_phys, pred_aif, dt
                )
                pred_myo_grouped = pred_myo.view(-1, T).unsqueeze(1)  # [B, 1, T]
                loss_params = criterion(pred_myo_grouped, convolved)
            else:
                loss_params = torch.tensor(0.0, device=device)

            total_loss = (
                config["training"]["loss_w_aif"] * loss_aif
                + config["training"]["loss_w_myo"] * loss_myo
                + config["training"]["loss_w_params"] * loss_params
            )

            total_loss.backward()

            if train_params:
                optimizer_params.step()
            if not freeze_myo:
                optimizer_myo.step()
            if not freeze_aif:
                optimizer_aif.step()

            total_epoch_loss += total_loss.item()
        total_losses.append(total_epoch_loss)

        with torch.no_grad():
            params_all = torch.exp(model_params(xy_mask_coords)).cpu().numpy()
            mean_params_history.append(params_all.mean(axis=0))

    return (
        model_aif,
        model_myo,
        model_params,
        total_losses,
        mean_params_history,
    )


def predict_param_maps(model_params, H, W):
    """Evaluate the parameter network on the full [H, W] grid.

    Returns: [H, W, 4] array of (Fp, vp, ve, PS).
    """
    x = np.linspace(0, 1, H).astype(np.float32)
    y = np.linspace(0, 1, W).astype(np.float32)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    coords_grid = torch.tensor(
        np.stack([xx, yy], axis=-1).reshape(-1, 2), dtype=torch.float32
    ).to(device)
    model_params.eval()
    with torch.no_grad():
        return torch.exp(model_params(coords_grid)).view(H, W, 4).cpu().numpy()

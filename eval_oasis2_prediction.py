# eval_oasis2_prediction.py
# -------------------------------------------------------------------
# Évalue un modèle AE3D+ConvLSTM pré-entraîné :
#   - Charge le dataset OASIS2 windowed
#   - Charge le modèle sauvegardé (ae3d_pretrain.pt + oasis2_pred.pt)
#   - Calcule MSE, PSNR, SSIM sur un subset
#   - Sauvegarde des figures comparatives (GT vs Prediction)
# -------------------------------------------------------------------
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from models.ae3d import AE3D
from models.convlstm3d import ConvLSTM3D
from dataset_oasis2_temporal import OASIS2Windowed

# ---------- Config ----------
CSV = "data/splits/oasis2_index.csv"
MODEL_PATH = "models/oasis2_pred.pt"
SAVE_FIGS = "results_eval"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1
TARGET_SHAPE = (128,128,128)   # même que dans le training

os.makedirs(SAVE_FIGS, exist_ok=True)

# ---------- Metrics ----------
def mse_loss(x, y):
    return ((x - y) ** 2).mean().item()

def psnr(x, y, max_val=1.0):
    mse = ((x - y) ** 2).mean().item()
    if mse == 0: return 100
    return 20 * np.log10(max_val) - 10 * np.log10(mse)

def ssim3d(x, y, eps=1e-6):
    mu_x = x.mean()
    mu_y = y.mean()
    sigma_x = x.var()
    sigma_y = y.var()
    sigma_xy = ((x - mu_x) * (y - mu_y)).mean()
    C1 = 0.01**2
    C2 = 0.03**2
    num = (2*mu_x*mu_y + C1) * (2*sigma_xy + C2)
    den = (mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2) + eps
    return (num/den).item()

# ---------- Évaluation ----------
def evaluate(n_samples=5):
    # Dataset / Loader
    ds = OASIS2Windowed(CSV, window_size=3, target_shape=TARGET_SHAPE)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    # Modèles
    ae = AE3D(in_ch=1, base_ch=16, depth=4).to(DEVICE)
    convlstm = ConvLSTM3D(in_ch=ae.feature_dim, hid_ch=ae.feature_dim).to(DEVICE)

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    ae.load_state_dict(checkpoint["ae"])
    convlstm.load_state_dict(checkpoint["convlstm"])
    ae.eval(); convlstm.eval()

    metrics = {"MSE": [], "PSNR": [], "SSIM": []}

    with torch.no_grad():
        for i, batch in enumerate(dl):
            if i >= n_samples: break
            x_seq = batch["x_seq"].to(DEVICE)  # [B,T,1,D,H,W]
            y     = batch["y"].to(DEVICE)      # [B,1,D,H,W]

            B,T,C,D,H,W = x_seq.shape

            # Encode les volumes passés
            feats = []
            for t in range(T):
                z_t = ae.encode(x_seq[:, t])
                feats.append(z_t)
            feats = torch.stack(feats, dim=1)   # [B,T,Cz,D',H',W']

            # Prédiction ConvLSTM
            z_pred = convlstm(feats)
            y_pred = ae.decode(z_pred)

            # Normalisation [-1,1] -> [0,1] (pour PSNR et affichage)
            gt  = (y.squeeze().cpu().numpy() - y.min().item()) / (y.max().item()-y.min().item()+1e-8)
            prd = (y_pred.squeeze().cpu().numpy() - y_pred.min().item()) / (y_pred.max().item()-y_pred.min().item()+1e-8)

            # Metrics
            metrics["MSE"].append(mse_loss(torch.tensor(prd), torch.tensor(gt)))
            metrics["PSNR"].append(psnr(prd, gt))
            metrics["SSIM"].append(ssim3d(torch.tensor(prd), torch.tensor(gt)))

            # ---------- Figure ----------
            slice_idx = gt.shape[0]//2  # coupe axiale centrale
            fig, axs = plt.subplots(1,3, figsize=(12,4))
            axs[0].imshow(gt[slice_idx], cmap="gray"); axs[0].set_title("GT")
            axs[1].imshow(prd[slice_idx], cmap="gray"); axs[1].set_title("Pred")
            axs[2].imshow(np.abs(gt[slice_idx]-prd[slice_idx]), cmap="hot"); axs[2].set_title("Erreur")
            for a in axs: a.axis("off")
            plt.suptitle(f"Exemple {i+1} - SSIM={metrics['SSIM'][-1]:.3f}")
            plt.tight_layout()
            plt.savefig(os.path.join(SAVE_FIGS, f"sample_{i+1}.png"))
            plt.close()

    # Résumé
    print("=== Résultats Moyens ===")
    for k,v in metrics.items():
        print(f"{k}: {np.mean(v):.4f}")

if __name__ == "__main__":
    evaluate(n_samples=5)

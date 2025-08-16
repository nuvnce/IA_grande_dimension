# train_oasis2_prediction.py
# ------------------------------------------------------------------
# Pipeline :
# 1) AE3D pré-entraîne en reconstruction (optionnel mais recommandé)
# 2) ConvLSTM3D apprend à prédire z_{t+1} depuis z_{0..t}
# 3) Decoder reconstruit le volume préd it [B,1,D,H,W]
# Pertes : MSE + SSIM (optionnel) sur le volume prédit vs cible
# ------------------------------------------------------------------
import os, math, time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from models.ae3d import AE3D
from models.convlstm3d import ConvLSTM3D
from dataset_oasis2_temporal import OASIS2Windowed

# ---------- Config rapides ----------
CSV = "data/splits/oasis2_index.csv"
SAVE_DIR = "models"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1          # 3D -> mémoire haute; augmente si GPU costaud
NUM_WORKERS = 2
EPOCHS_AE = 5           # prétrain AE (augmenter à 20+ pour qualité)
EPOCHS_SEQ = 10         # entraînement séquentiel (augmenter à 50+)
WINDOW = 3              # K=3 (prédit t=2 depuis t=0,1)
TARGET_SHAPE = (64,64,64)  # adapter selon VRAM (peut descendre à 96^3)

os.makedirs(SAVE_DIR, exist_ok=True)

# ---------- (optionnel) SSIM 3D simple ----------
def ssim3d(x, y, eps=1e-6):
    # SSIM "rapide" sur patch global : approximatif mais utile comme régularisation
    mu_x = x.mean()
    mu_y = y.mean()
    sigma_x = x.var()
    sigma_y = y.var()
    sigma_xy = ((x - mu_x) * (y - mu_y)).mean()
    C1 = 0.01**2
    C2 = 0.03**2
    num = (2*mu_x*mu_y + C1) * (2*sigma_xy + C2)
    den = (mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2) + eps
    return num / den

def main():
    # ------------------ Datasets / Loaders ------------------
    ds = OASIS2Windowed(CSV, window_size=WINDOW, target_shape=TARGET_SHAPE)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)

    # ------------------ Modèles ------------------
    ae = AE3D(in_ch=1, base_ch=8, depth=3).to(DEVICE)      # base_ch=16 pour économie VRAM
    # NB: l'encodeur réduit D/H/W par 2^(depth-1) ~= 2^3 = 8 -> cartes 16x plus petites
    convlstm = ConvLSTM3D(in_ch=ae.feature_dim, hid_ch=ae.feature_dim).to(DEVICE)

    # ------------------ Phase 1 : Prétrain AE en reconstruction ------------------
    opt = optim.Adam(ae.parameters(), lr=1e-4)
    mse = nn.MSELoss()

    print(f"==> Phase 1: Prétrain AE3D pendant {EPOCHS_AE} epochs")
    for epoch in range(1, EPOCHS_AE+1):
        ae.train()
        running = 0.0
        nvox = 0
        for batch in dl:
            # On prend toutes les frames de la fenêtre comme exemples de reconstruction
            # (x_seq: [B,K-1,1,D,H,W], y: [B,1,D,H,W]) -> concat pour plus de samples
            x_seq = batch["x_seq"].to(DEVICE)  # [B, K-1, 1, D, H, W]
            y     = batch["y"].to(DEVICE)      # [B, 1, D, H, W]
            vols  = torch.cat([x_seq, y.unsqueeze(1)], dim=1).flatten(0,1)  # -> [B*K,1,D,H,W]

            opt.zero_grad()
            x_hat, _ = ae(vols)
            loss = mse(x_hat, vols) * 0.7 + (1 - ssim3d(x_hat, vols)) * 0.3
            loss.backward()
            opt.step()

            running += loss.item() * vols.size(0)
            nvox    += vols.size(0)

        print(f"[AE] Epoch {epoch}/{EPOCHS_AE} - loss={running/max(nvox,1):.4f}")

    torch.save(ae.state_dict(), os.path.join(SAVE_DIR, "ae3d_pretrain.pt"))
    print("✅ AE3D sauvegardé.")

    # ------------------ Phase 2 : Séquentiel (ConvLSTM sur features) ------------------
    opt2 = optim.Adam(list(convlstm.parameters()) + list(ae.decoder.parameters()), lr=1e-4)
    # On fige l'encodeur pendant quelques epochs pour stabiliser, puis on pourra défiger
    for p in ae.encoder.parameters():
        p.requires_grad = False

    print(f"==> Phase 2: Entraînement séquentiel pendant {EPOCHS_SEQ} epochs")
    for epoch in range(1, EPOCHS_SEQ+1):
        ae.train(); convlstm.train()
        running = 0.0
        nb = 0
        for batch in dl:
            x_seq = batch["x_seq"].to(DEVICE)  # [B,K-1,1,D,H,W]
            y     = batch["y"].to(DEVICE)      # [B,1,D,H,W]

            B, T, C, D, H, W = x_seq.shape

            # Encode chaque pas de temps -> séquence de features [B,T,Cz,D',H',W']
            feats = []
            with torch.no_grad():
                for t in range(T):
                    z_t = ae.encode(x_seq[:, t])     # [B,Cz,D',H',W']
                    feats.append(z_t)
            feats = torch.stack(feats, dim=1)        # [B,T,Cz,D',H',W']

            # Prédire feature de t+1 via ConvLSTM (en sortie: même shape que z)
            z_pred = convlstm(feats)                 # [B,Cz,D',H',W']

            # Décode en volume
            y_pred = ae.decode(z_pred)               # [B,1,D,H,W]

            # Pertes : MSE + (1-SSIM)
            loss = mse(y_pred, y) * 0.7 + (1 - ssim3d(y_pred, y)) * 0.3

            opt2.zero_grad()
            loss.backward()
            opt2.step()

            running += loss.item() * B
            nb      += B

        print(f"[SEQ] Epoch {epoch}/{EPOCHS_SEQ} - loss={running/max(nb,1):.4f}")

        # (optionnel) défiger encodeur après N epochs pour fine-tuning bout-en-bout
        if epoch == max(2, EPOCHS_SEQ//3):
            for p in ae.encoder.parameters():
                p.requires_grad = True
            opt2 = optim.Adam(list(convlstm.parameters()) + list(ae.parameters()), lr=5e-5)
            print("🔓 Encodeur défigé pour fine-tuning bout-en-bout (LR=5e-5).")

    torch.save({
        "ae": ae.state_dict(),
        "convlstm": convlstm.state_dict()
    }, os.path.join(SAVE_DIR, "oasis2_pred.pt"))
    print("✅ Modèles sauvegardés.")

if __name__ == "__main__":
    main()

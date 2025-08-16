# models/convlstm3d.py
# ----------------------------------------------------------
# ConvLSTM 3D "spatio-temporel" sur cartes de features 3D :
# - entrée : séquence [B,T,C,D',H',W']
# - sortie : état caché final -> puis 1x1x1 conv pour projeter
# ----------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvLSTM3DCell(nn.Module):
    def __init__(self, in_ch, hid_ch, k=3, p=1):
        super().__init__()
        self.hid_ch = hid_ch
        self.conv = nn.Conv3d(in_ch + hid_ch, 4 * hid_ch, k, padding=p)

    def forward(self, x, h, c):
        # x: [B,in_ch,D,H,W], h,c: [B,hid_ch,D,H,W]
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c

class ConvLSTM3D(nn.Module):
    """
    Un seul layer ConvLSTM3D pour simplicité. Empilable si besoin.
    """
    def __init__(self, in_ch, hid_ch):
        super().__init__()
        self.cell = ConvLSTM3DCell(in_ch, hid_ch)
        self.proj = nn.Conv3d(hid_ch, in_ch, 1)  # projection vers espace des features

    def forward(self, x_seq):
        """
        x_seq: [B,T,C,D,H,W]  (C = nb de canaux de features, D/H/W réduits)
        Retourne :
          - y_seq_hat (optionnel) ou y_hat_{t+1}; ici on retourne l'état final projeté.
        """
        B,T,C,D,H,W = x_seq.shape
        device = x_seq.device
        h = torch.zeros(B, self.cell.hid_ch, D, H, W, device=device)
        c = torch.zeros_like(h)
        for t in range(T):
            h, c = self.cell(x_seq[:, t], h, c)
        # projection dans le même espace que l'encodeur pour décodage
        z_pred = self.proj(h)  # [B,C,D,H,W] (C == in_ch)
        return z_pred

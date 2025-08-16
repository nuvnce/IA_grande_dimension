# dataset_oasis2_temporal.py
# ----------------------------------------------------------
# Charge oasis2_index.csv (converti) et renvoie des séquences :
#   Input : volumes t=0..(K-2)
#   Cible : volume t=(K-1)
# avec fenêtrage glissant par sujet (K = window_size).
# On redimensionne les volumes à une taille gérable (ex: 128^3).
# ----------------------------------------------------------
import os
import pandas as pd
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F

def load_volume(path, dtype=np.float32):
    vol = nib.load(path).get_fdata().astype(dtype)
    # normalisation robuste : centrer, échelle écart-type (z-score)
    mu, sigma = vol.mean(), vol.std() + 1e-8
    vol = (vol - mu) / sigma
    return vol

def resize_3d(tensor, target_shape):
    """
    tensor : torch.Tensor, shape [C,D,H,W] ou [D,H,W]
    target_shape : tuple (TD,TH,TW)
    """
    if tensor.ndim == 3:  # [D,H,W] -> [1,D,H,W]
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 5:  # [1,1,D,H,W] -> squeeze canal en trop
        tensor = tensor.squeeze(0)

    c, d, h, w = tensor.shape
    tensor = tensor.unsqueeze(0)  # [1,C,D,H,W] pour interpolate
    tensor = torch.nn.functional.interpolate(
        tensor,
        size=target_shape,
        mode="trilinear",
        align_corners=False
    )
    return tensor.squeeze(0)  # -> [C,TD,TH,TW]


class OASIS2Windowed(Dataset):
    def __init__(self, csv_path, window_size=3, target_shape=(128,128,128)):
        """
        csv_path: data/splits/oasis2_index.csv
        window_size: nombre de pas de temps par fenêtre (K)
        target_shape: dimension volumique uniforme pour le réseau
        """
        self.df = pd.read_csv(csv_path)
        # ordre temporel : par "visit" (MR1,MR2,...) puis scan_idx
        self.df['visit_num'] = self.df['visit'].str.extract(r'(\d+)').astype(int)
        self.df = self.df.sort_values(['subject_id','visit_num','scan_idx'])
        self.window = window_size
        self.target_shape = target_shape

        # Regroupe chemins par sujet -> liste ordonnée de scans
        self.series = []
        for sid, sdf in self.df.groupby('subject_id'):
            paths = sdf['file_path'].tolist()
            # Fenêtres glissantes de taille K
            if len(paths) >= window_size:
                for start in range(0, len(paths) - window_size + 1):
                    end = start + window_size
                    self.series.append((sid, paths[start:end]))

    def __len__(self):
        return len(self.series)

    def __getitem__(self, idx):
        sid, paths = self.series[idx]
        vols = []
        for p in paths:
            v = load_volume(p)  # numpy [D,H,W]
            v = torch.from_numpy(v).unsqueeze(0)  # -> [1,D,H,W]
            v = resize_3d(v, self.target_shape)   # -> [1,TD,TH,TW]
            vols.append(v)
        vols = torch.stack(vols, dim=0)  # [K,1,D,H,W]
        x = vols[:-1]  # t=0..K-2
        y = vols[-1]   # t=K-1
        return {
            "subject_id": sid,
            "x_seq": x,   # [K-1,1,D,H,W]
            "y": y        # [1,D,H,W]
        }

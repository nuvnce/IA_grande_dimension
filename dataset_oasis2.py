import torch
from torch.utils.data import Dataset
import pandas as pd
import nibabel as nib
import numpy as np
import os

class OASIS2TemporalDataset(Dataset):
    """
    Dataset OASIS-2 pour séquences temporelles IRM.
    Charge toutes les visites d'un patient dans l'ordre MR1 → MR2 → ...
    """

    def __init__(self, csv_path, transform=None, dtype=np.float32):
        """
        Args:
            csv_path (str): chemin vers oasis2_index.csv
            transform (callable, optional): transformations à appliquer aux volumes
            dtype (np.dtype, optional): type numpy pour les données
        """
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.dtype = dtype

        # Regroupement par patient
        self.subject_ids = sorted(self.df['subject_id'].unique())

    def __len__(self):
        return len(self.subject_ids)

    def __getitem__(self, idx):
        subject_id = self.subject_ids[idx]
        subj_df = self.df[self.df['subject_id'] == subject_id]

        # Trie par visite puis par scan_idx
        subj_df = subj_df.sort_values(by=["visit", "scan_idx"])

        volumes = []
        for _, row in subj_df.iterrows():
            vol = nib.load(row['file_path']).get_fdata().astype(self.dtype)

            # Normalisation simple [0,1]
            vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)

            if self.transform:
                vol = self.transform(vol)

            volumes.append(vol)

        # On renvoie un tenseur [T, D, H, W]
        volumes = np.stack(volumes, axis=0)
        volumes = torch.from_numpy(volumes).unsqueeze(1)  # [T, 1, D, H, W]
        return {
            "subject_id": subject_id,
            "volumes": volumes
        }

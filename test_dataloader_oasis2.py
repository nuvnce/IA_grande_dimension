from torch.utils.data import DataLoader
from dataset_oasis2 import OASIS2TemporalDataset
import matplotlib.pyplot as plt

# Chemin vers l'index
csv_path = "data/splits/oasis2_index.csv"

# Dataset
dataset = OASIS2TemporalDataset(csv_path)

# DataLoader
loader = DataLoader(dataset, batch_size=1, shuffle=False)

# Test : récupérer un patient et afficher une coupe centrale pour chaque visite
batch = next(iter(loader))
volumes = batch['volumes'][0]  # [T, 1, D, H, W]
subject_id = batch['subject_id'][0]

print(f"Patient: {subject_id}, séquence shape = {volumes.shape}")

slice_idx = volumes.shape[2] // 2

fig, axes = plt.subplots(1, volumes.shape[0], figsize=(15, 5))
for t in range(volumes.shape[0]):
    axes[t].imshow(volumes[t, 0, slice_idx, :, :], cmap='gray')
    axes[t].set_title(f"Visite {t}")
    axes[t].axis("off")

plt.show()

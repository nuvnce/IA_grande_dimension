import os, csv, nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

CSV = "data/splits/index.csv"

def robust_norm(vol, pmin=0.5, pmax=99.5, eps=1e-6):
    vmin, vmax = np.percentile(vol, [pmin, pmax])
    vol = np.clip(vol, vmin, vmax)
    mu, sigma = vol.mean(), vol.std() + eps
    return (vol - mu) / sigma

with open(CSV) as f:
    rows = list(csv.DictReader(f))

assert len(rows) > 0, "index.csv vide — vérifie data/brats/"
sample = rows[0]
img = nib.load(sample["image_path"]).get_fdata()
print("Shape image :", img.shape)

# Cas 4 canaux (BraTS tel que tu l'as montré)
if img.ndim == 4 and img.shape[-1] == 4:
    H,W,D,C = img.shape
    z = D//2
    img = img.astype(np.float32)
    for c in range(C):
        img[..., c] = robust_norm(img[..., c])
    mods = ["FLAIR","T1","T1CE","T2"]
    plt.figure(figsize=(12,3))
    for c in range(C):
        plt.subplot(1,4,c+1)
        plt.imshow(img[:,:,z,c].T, cmap="gray", origin="lower")
        plt.title(mods[c] if c < len(mods) else f"Mod {c}")
        plt.axis("off")
    plt.suptitle(f"{os.path.basename(sample['image_path'])} — slice {z}")
    plt.show()
else:
    # Cas volumique mono-canale
    H,W,D = img.shape[:3]
    z = D//2
    img = robust_norm(img.astype(np.float32))
    plt.imshow(img[:,:,z].T, cmap="gray", origin="lower")
    plt.title(f"{os.path.basename(sample['image_path'])} — slice {z}")
    plt.axis("off")
    plt.show()

# Si masque dispo, vérif rapide
if sample["has_mask"] == "1" and sample["mask_path"]:
    msk = nib.load(sample["mask_path"]).get_fdata()
    print("Shape masque :", msk.shape, "labels uniques:", np.unique(msk).tolist())

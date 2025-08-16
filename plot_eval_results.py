import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

# =============================
# Config
# =============================
RESULTS_DIR = "results_eval"   # dossier où eval sauve les volumes
OUTPUT_DIR = "figures"         # dossier où sauver les figures
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================
# Fonctions utilitaires
# =============================

def plot_slice(real_vol, pred_vol, slice_idx, subject_id, out_path):
    """
    Affiche côte à côte : réel | prédit | différence
    """
    diff = np.abs(real_vol - pred_vol)

    fig, axs = plt.subplots(1, 3, figsize=(12, 4))

    axs[0].imshow(real_vol[:, :, slice_idx].T, cmap="gray", origin="lower")
    axs[0].set_title("Réel")
    axs[0].axis("off")

    axs[1].imshow(pred_vol[:, :, slice_idx].T, cmap="gray", origin="lower")
    axs[1].set_title("Prédit")
    axs[1].axis("off")

    axs[2].imshow(diff[:, :, slice_idx].T, cmap="hot", origin="lower")
    axs[2].set_title("Différence")
    axs[2].axis("off")

    plt.suptitle(f"Sujet {subject_id} - Coupe {slice_idx}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# =============================
# Main
# =============================

def main():
    # Chercher paires de volumes (real, pred)
    subjects = set()
    for f in os.listdir(RESULTS_DIR):
        if f.endswith("_real.nii.gz"):
            subjects.add(f.replace("_real.nii.gz", ""))

    print(f"[INFO] {len(subjects)} sujets trouvés pour visualisation")

    for subj in subjects:
        real_path = os.path.join(RESULTS_DIR, f"{subj}_real.nii.gz")
        pred_path = os.path.join(RESULTS_DIR, f"{subj}_pred.nii.gz")

        if not (os.path.exists(real_path) and os.path.exists(pred_path)):
            continue

        # Charger volumes
        real_vol = nib.load(real_path).get_fdata()
        pred_vol = nib.load(pred_path).get_fdata()

        # Sélectionner quelques coupes clés (début, milieu, fin)
        slices = [real_vol.shape[2] // 4,
                  real_vol.shape[2] // 2,
                  3 * real_vol.shape[2] // 4]

        for s in slices:
            out_file = os.path.join(OUTPUT_DIR, f"{subj}_slice{s}.png")
            plot_slice(real_vol, pred_vol, s, subj, out_file)
            print(f"[OK] Figure sauvegardée : {out_file}")


if __name__ == "__main__":
    main()

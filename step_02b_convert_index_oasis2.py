import os
import csv
import nibabel as nib

# Dossier racine contenant tes données originales (hdr/img)
OASIS_DIR = "data/oasis2"
# Dossier de sortie (où mettre les .nii.gz convertis)
OUT_DIR = "data/oasis2_nifti"
# Fichier index CSV
INDEX_FILE = "data/splits/oasis2_index.csv"

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(INDEX_FILE), exist_ok=True)

    rows = []
    n = 0

    # Parcourir tous les sujets
    for subject in sorted(os.listdir(OASIS_DIR)):
        subj_dir = os.path.join(OASIS_DIR, subject)
        if not os.path.isdir(subj_dir):
            continue

        # Parcourir visites (MR1, MR2…)
        for visit in sorted(os.listdir(subj_dir)):
            raw_dir = os.path.join(subj_dir, visit, "RAW")
            if not os.path.isdir(raw_dir):
                continue

            # Parcourir tous les fichiers .hdr
            for fname in sorted(os.listdir(raw_dir)):
                # Tes fichiers sont du type "mpr-1.nifti.hdr"
                if fname.endswith((".hdr", ".nifti.hdr")):
                    src = os.path.join(raw_dir, fname)
                    scan_id = fname.replace(".nifti.hdr", "").replace(".hdr", "")

                    out_dir = os.path.join(OUT_DIR, subject)
                    os.makedirs(out_dir, exist_ok=True)
                    out_path = os.path.join(out_dir, f"visit_{visit}_{scan_id}.nii.gz")

                    try:
                        img = nib.load(src)
                        nib.save(img, out_path)
                        rel_path = os.path.relpath(out_path, start="data")

                        print(f"[CONVERT] {src} -> {out_path}")
                        rows.append([subject, visit, scan_id, rel_path])
                        n += 1
                    except Exception as e:
                        print(f"[ERREUR] Impossible de convertir {src} : {e}")

    # Écrire l’index CSV
    with open(INDEX_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subject", "visit", "scan_id", "path"])
        writer.writerows(rows)

    print(f"\n✅ Conversion + index écrit : {INDEX_FILE} ({n} lignes)")

if __name__ == "__main__":
    main()

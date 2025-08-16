# 🧠 IA en Grande Dimension – Partie 2 : Prédiction Temporelle (OASIS-2)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red)
![Status](https://img.shields.io/badge/Status-In_Progress-yellow)

---

## 📌 Description
Ce projet implémente un pipeline complet pour la **prédiction temporelle d’IRM cérébrales longitudinales** issues de la base **OASIS-2**.  
Il repose sur un **AutoEncoder 3D (AE3D)** couplé à un **ConvLSTM 3D**, permettant de modéliser la progression du cerveau d’un patient entre deux visites médicales.

L’objectif principal est de :
- Prétraiter et convertir les données brutes OASIS-2.  
- Entraîner un modèle de prédiction basé sur des séquences IRM.  
- Évaluer la performance avec des métriques standards (MSE, SSIM, PSNR).  
- Générer des figures de comparaison entre volumes **réels** et **prédits**.  

---

## 📂 Architecture du projet
```

IA\_grande\_dim/
│── data/                        # Données brutes et converties
│   ├── oasis2/                   # Données originales (.hdr/.img)
│   ├── oasis2\_nifti/             # Données converties en .nii.gz
│   └── splits/                   # Index + splits train/val/test
│
│── models/                       # Sauvegarde du modèle entraîné
│   └── oasis2\_pred.pt
│
│── results\_eval/                 # Résultats de l’évaluation
│   ├── metrics.csv
│   ├── OAS2\_xxxx\_real.nii.gz
│   ├── OAS2\_xxxx\_pred.nii.gz
│   └── ...
│
│── figures/                      # Figures générées pour rapport
│   ├── OAS2\_xxxx\_slice60.png
│   ├── OAS2\_xxxx\_slice90.png
│   └── ...
│
│── dataset\_oasis2.py             # Dataset OASIS-2
│── dataset\_oasis2\_temporal.py    # Dataset temporel (séquences)
│── step\_02\_check\_sample.py       # Vérification d’échantillon
│── step\_02b\_convert\_index\_oasis2.py  # Conversion hdr/img → nii.gz
│
│── train\_oasis2\_prediction.py    # Script d’entraînement
│── eval\_oasis2\_prediction.py     # Script d’évaluation
│── plot\_eval\_results.py          # Script de visualisation
│
│── requirements.txt              # Dépendances Python
│── README.md                     # Documentation principale
│── rapport\_partie2.md            # Rapport détaillé de la partie 2

````

---

## ⚙️ Installation

### 1️⃣ Cloner le dépôt
```bash
git clone <repo_url>
cd IA_grande_dim
````

### 2️⃣ Créer et activer un environnement virtuel

```bash
python -m venv env
source env/bin/activate   # (Linux/Mac)
env\Scripts\activate      # (Windows)
```

### 3️⃣ Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## 🚀 Utilisation

### 🔹 1. Conversion des données

Convertir les fichiers `.hdr/.img` en `.nii.gz` et générer un index CSV :

```bash
python step_02b_convert_index_oasis2.py
```

### 🔹 2. Vérification d’un échantillon

Visualiser un volume pour contrôle :

```bash
python step_02_check_sample.py
```

### 🔹 3. Entraînement

Lancer l’apprentissage (prétraining AE3D + training AE3D+ConvLSTM) :

```bash
python train_oasis2_prediction.py
```

### 🔹 4. Évaluation

Évaluer le modèle et générer les métriques :

```bash
python eval_oasis2_prediction.py
```

### 🔹 5. Visualisation

Tracer les figures comparatives (**Réel | Prédit | Différence**) :

```bash
python plot_eval_results.py
```

---

## 📊 Résultats

* **Métriques calculées** :

  * MSE (Mean Squared Error)
  * PSNR (Peak Signal-to-Noise Ratio)
  * SSIM (Structural Similarity Index)

* **Résultats numériques** :
  Sauvegardés dans `results_eval/metrics.csv`.

* **Visualisations** :
  Générées dans `figures/` :
  ![Exemple Figure](https://via.placeholder.com/500x250.png?text=GT+vs+Pred+vs+Diff)

---

## ⚠️ Problèmes rencontrés

* Conversion initiale complexe des fichiers `.hdr/.img` → `.nii.gz`.
* Données incomplètes (certains patients sans toutes les séquences).
* Forte consommation mémoire en CPU, entraînement lent sans GPU.

---

## 📖 Références

* Marcus DS, et al. (2007). *Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI Data in Young, Middle Aged, Nondemented, and Demented Older Adults*.
* Shi, X., et al. (2015). *Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting*.
* Kingma, D.P., & Welling, M. (2014). *Auto-Encoding Variational Bayes*.

---

## ✍️ Auteur

Projet réalisé par **Daniel Essonani**
Dans le cadre du cours *IA en Grande Dimension – UCAO 2025*


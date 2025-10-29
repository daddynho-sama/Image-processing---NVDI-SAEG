import cv2
import numpy as np
import os

def compute_ndvi(rgb_path, nir_path, out_path):
    # Récupère la bande Rouge et la bande NIR
    rgb = cv2.imread(rgb_path, cv2.IMREAD_UNCHANGED)
    nir = cv2.imread(nir_path, cv2.IMREAD_UNCHANGED)

    # Suppose le canal rouge en RGB est à l'indice 2
    red = rgb[:, :, 2].astype(np.float32)
    nir = nir.astype(np.float32)

    # Évite la division par zéro
    ndvi = (nir - red) / (nir + red + 1e-6)
    ndvi = np.clip(ndvi, -1, 1)

    # Sauvegarde le NDVI (float32 en .npy ou .tif)
    np.save(out_path, ndvi.astype(np.float32))

# Exemple d'utilisation
rgb_path = "mon_champ/2025-01-10_RGB.tif"
nir_path = "mon_champ/2025-01-10_NIR.tif"
out_path = "mon_champ/2025-01-10_NDVI.npy"
compute_ndvi(rgb_path, nir_path, out_path)

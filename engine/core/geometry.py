"""Géométrie générique : redressement d'une zone quadrilatère à l'échelle voulue."""
import cv2
import numpy as np


def redresser(image, coins, largeur_mm, hauteur_mm, px_par_mm):
    """Redresse le quadrilatère `coins` (HG, HD, BD, BG, en pixels de l'image) en un rectangle.

    La sortie fait largeur_mm * px_par_mm de large : 1 px = 1/px_par_mm mm.
    """
    largeur = int(round(largeur_mm * px_par_mm))
    hauteur = int(round(hauteur_mm * px_par_mm))
    src = np.array(coins, dtype=np.float32)
    dst = np.array([[0, 0], [largeur - 1, 0], [largeur - 1, hauteur - 1], [0, hauteur - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, m, (largeur, hauteur), flags=cv2.INTER_AREA)

"""Extrait les masques de zones (barre, plaque) du gabarit Template_Zones.jpg.

Usage : python -m bench.masques IMAGES_SELECTIONNEES/Ref/Template_Zones.jpg outputs/masques
Le gabarit est en JPEG : les couleurs sont approximatives, donc on seuille puis on nettoie.
"""
import sys
from pathlib import Path

import cv2
import numpy as np


def extraire(chemin_gabarit):
    img = cv2.imread(str(chemin_gabarit))
    b, g, r = [img[:, :, i].astype(int) for i in range(3)]
    rouge = ((r > 150) & (g < 110) & (b < 110)).astype(np.uint8) * 255
    vert = ((g > 150) & (r < 120) & (b < 120)).astype(np.uint8) * 255
    noyau = np.ones((5, 5), np.uint8)
    rouge = cv2.morphologyEx(rouge, cv2.MORPH_OPEN, noyau)
    vert = cv2.morphologyEx(vert, cv2.MORPH_OPEN, noyau)
    return rouge, vert


if __name__ == "__main__":
    gabarit, sortie = Path(sys.argv[1]), Path(sys.argv[2])
    sortie.mkdir(parents=True, exist_ok=True)
    barre, plaque = extraire(gabarit)
    cv2.imwrite(str(sortie / "masque_barre.png"), barre)
    cv2.imwrite(str(sortie / "masque_plaque.png"), plaque)
    for nom, m in (("barre", barre), ("plaque", plaque)):
        ys, xs = np.where(m > 0)
        print(nom, m.shape, "pixels", len(xs), "x", xs.min(), xs.max(), "y", ys.min(), ys.max())

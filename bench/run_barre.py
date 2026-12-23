"""Perte de matière de la barre sur les extrémités nues (hors tôle/gaine). Épaisseur verticale de la barre colonne par colonne,
comparée à l'épaisseur nominale (médiane robuste du tronçon) : une perte = épaisseur manquante >= 5 mm.
Usage : python -m bench.run_barre <photos> <gabarit>"""
import sys
from pathlib import Path
import cv2, numpy as np
from bench.run_tout import masques, charger, PX, Y_PLAQUE

def profil(im, x0, x1):
    nb = cv2.morphologyEx((im[:Y_PLAQUE + 20].min(axis=2) < 235).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    top = np.full(im.shape[1], np.nan); bot = top.copy()
    for x in range(x0, x1):
        ys = np.where(nb[:Y_PLAQUE, x])[0]
        if len(ys):
            r = np.split(ys, np.where(np.diff(ys) > 1)[0] + 1)[0]; top[x], bot[x] = r[0], r[-1]
    return top, bot

if __name__ == "__main__":
    photos, gab = map(Path, sys.argv[1:3]); vert, bleu, orange = masques(gab)
    xs = np.where(orange.any(axis=0))[0]; xl, xr = xs.min(), xs.max()
    for f in sorted(photos.glob("DSC_*_Cal*e.JPG")):
        im = charger(f); top, bot = profil(im, 0, im.shape[1]); ep = (bot - top) / PX
        for nom, a, b in (("gauche", 0, xl - 20), ("droite", xr + 20, im.shape[1])):
            seg = ep[a:b]; seg = seg[~np.isnan(seg)]
            if len(seg) < 50: print(f.stem[4:8], nom, "pas de barre"); continue
            nominal = float(np.percentile(seg, 85)); manque = nominal - ep[a:b]
            ok = manque >= 5
            print(f.stem[4:8], nom, f"nominal {nominal:.0f} mm, perte max {np.nanmax(manque):.1f} mm, longueur >=5 mm {ok.sum()/PX:.0f} mm, ép. min {np.nanmin(seg):.0f} mm")

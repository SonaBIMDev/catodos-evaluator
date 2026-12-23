"""Manque de matière = zone verte du gabarit non couverte par la tôle (définition du POC, Pierre).
Usage : python -m bench.run_manque_vert <photos> <masques> <sortie>"""
import csv, sys
from pathlib import Path
import cv2, numpy as np
from engine.icl.bord import _fond_exterieur

REDUC = 4
PX_MM = 5.9 / REDUC
SEUIL_MM = 5.0

if __name__ == "__main__":
    photos, masques, sortie = map(Path, sys.argv[1:4]); sortie.mkdir(parents=True, exist_ok=True)
    m0 = cv2.imread(str(masques / "masque_plaque.png"), 0)
    lignes = []
    fichiers = sorted(photos.glob("DSC_*_Cal*e.JPG")) + [photos / "Ref" / "Ref_Recto_Catodo.jpeg"]
    for f in fichiers:
        img = cv2.imread(str(f), cv2.IMREAD_REDUCED_COLOR_4)
        m = cv2.resize(m0, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        manque = (_fond_exterieur(img) & m).astype(np.uint8)
        # on ne garde que les parties épaisses d'au moins 5 mm
        k = max(3, int(SEUIL_MM * PX_MM) | 1)
        epais = cv2.morphologyEx(manque, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(epais, connectivity=8)
        dt = cv2.distanceTransform(epais, cv2.DIST_L2, 5)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            lignes.append([f.stem, i, round(a / PX_MM ** 2), round(w / PX_MM), round(h / PX_MM), round(float(dt[lab == i].max()) * 2 / PX_MM, 1)])
        tot = round(float(manque.sum()) / PX_MM ** 2); epa = round(float(epais.sum()) / PX_MM ** 2)
        lignes.append([f.stem, "total", tot, "", "", ""]); lignes.append([f.stem, "total >=5 mm", epa, "", "", ""])
        ov = img.copy(); ov[manque > 0] = (0, 255, 0)
        cv2.imwrite(str(sortie / f"{f.stem}_manque.jpg"), cv2.resize(ov, None, fx=0.5, fy=0.5))
    with open(sortie / "manque_vert.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["photo", "zone", "aire_mm2", "largeur_mm", "hauteur_mm", "epaisseur_max_mm"]); w.writerows(lignes)
    for l in lignes: print(*l)

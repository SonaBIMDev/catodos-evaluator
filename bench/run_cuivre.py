"""Mesure du cuivre sur les photos calées. Usage : python -m bench.run_cuivre <photos> <masques> <sortie>"""
import csv, sys
from pathlib import Path
import cv2, numpy as np
from engine.icl.cuivre import mesurer

PX_MM_PLEIN = 5.9
REDUC = 4

if __name__ == "__main__":
    photos, masques, sortie = map(Path, sys.argv[1:4])
    sortie.mkdir(parents=True, exist_ok=True)
    px = PX_MM_PLEIN / REDUC
    lignes = []
    for f in sorted(photos.glob("DSC_*_Cal*e.JPG")):
        img = cv2.imread(str(f), cv2.IMREAD_REDUCED_COLOR_4)
        for nom in ("plaque", "barre"):
            m = cv2.imread(str(masques / f"masque_{nom}.png"), 0)
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            pct, cu = mesurer(img, m, px)
            lignes.append((f.stem, nom, round(pct, 2)))
            if nom == "plaque":
                ov = img.copy(); ov[cu > 0] = (255, 0, 255)
                ov = cv2.addWeighted(img, 0.5, ov, 0.5, 0)
                cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ov, cnt, -1, (0, 255, 0), 3)
                cv2.imwrite(str(sortie / f"{f.stem}_cuivre.jpg"), cv2.resize(ov, None, fx=0.5, fy=0.5))
    with open(sortie / "cuivre.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["photo", "zone", "cuivre_pct"]); w.writerows(lignes)
    for l in lignes: print(*l)

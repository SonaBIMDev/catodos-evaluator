"""Pitting sur les cathodes calées. Usage : python -m bench.run_pitting_cathodes <photos> <masques> <sortie>"""
import csv, sys
from pathlib import Path
import cv2, numpy as np
from engine.icl.pitting import analyser_zone

REDUC = 2
PX_MM = 5.9 / REDUC

if __name__ == "__main__":
    photos, masques, sortie = map(Path, sys.argv[1:4])
    sortie.mkdir(parents=True, exist_ok=True)
    m0 = cv2.imread(str(masques / "masque_plaque.png"), 0)
    lignes = []
    for f in sorted(photos.glob("DSC_*_Cal*e.JPG")):
        img = cv2.imread(str(f), cv2.IMREAD_REDUCED_COLOR_2)
        m = cv2.resize(m0, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        r = analyser_zone(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), m, PX_MM)
        lignes.append([f.stem] + [r[k] for k in ("candidates_avant_filtre", "piqures", "densite_par_cm2", "part_piqures_pct", "grandes_taches", "part_grandes_taches_pct")])
        ov = img.copy(); ov[r["_gros"]] = (255, 160, 0); ov[r["_piq"]] = (0, 0, 255)
        ov = cv2.addWeighted(img, 0.5, ov, 0.5, 0)
        cv2.imwrite(str(sortie / f"{f.stem}_pitting.jpg"), cv2.resize(ov, None, fx=0.5, fy=0.5))
    with open(sortie / "pitting_cathodes.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["photo", "avant_filtre", "piqures", "densite_cm2", "part_piq_pct", "grandes_taches", "part_grandes_pct"]); w.writerows(lignes)
    for l in lignes: print(*l)

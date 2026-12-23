"""Manque de matière sur les bords. Usage : python -m bench.run_bords <photos> <masques> <sortie>"""
import sys
from pathlib import Path
import cv2, numpy as np
from engine.icl.bord import mesurer_bords_ajuste as mesurer_bords

REDUC = 4
PX_MM = 5.9 / REDUC

if __name__ == "__main__":
    photos, masques, sortie = map(Path, sys.argv[1:4])
    sortie.mkdir(parents=True, exist_ok=True)
    m0 = cv2.imread(str(masques / "masque_plaque.png"), 0)
    for f in sorted(photos.glob("DSC_*_Cal*e.JPG")):
        img = cv2.imread(str(f), cv2.IMREAD_REDUCED_COLOR_4)
        m = cv2.resize(m0, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        r = mesurer_bords(img, m, PX_MM)
        print(f.stem)
        for nom in ("gauche", "droit", "bas"):
            print("  ", nom, "max", r[nom]["max_mm"], "mm (brut", r[nom]["brut_max_mm"], ") ; tronçons >= 5 mm :", r[nom]["troncons"][:6])
        ov = img.copy()
        ov[r["_fond"]] = (ov[r["_fond"]] * 0.6).astype(np.uint8)
        ys, xs = np.where(m > 0)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        cv2.rectangle(ov, (x0, y0), (x1, y1), (0, 255, 0), 2)
        mg = int(10 * PX_MM)
        for nom in ("gauche", "droit"):
            d = r[nom]
            for a, b, _, _ in d["troncons"]:
                x = x0 if nom == "gauche" else x1
                cv2.line(ov, (x, d["decalage_px"] + a), (x, d["decalage_px"] + b), (0, 0, 255), 8)
        for a, b, _, _ in r["bas"]["troncons"]:
            cv2.line(ov, (r["bas"]["decalage_px"] + a, y1), (r["bas"]["decalage_px"] + b, y1), (0, 0, 255), 8)
        cv2.imwrite(str(sortie / f"{f.stem}_bords.jpg"), cv2.resize(ov, None, fx=0.5, fy=0.5))

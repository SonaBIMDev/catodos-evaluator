"""Compare les détections SonaBIM aux zones marquées par Paula (masques de bench.gt_paula).
Usage : python -m bench.eval_gt <photos> <gabarit> <masques_paula>"""
import sys
from pathlib import Path
import cv2, numpy as np
from engine.icl.cuivre import mesurer
from engine.icl.pitting import analyser_zone
from bench.run_tout import masques, charger, PX
from bench.carte_pitting import FEN_MM, ALERTE

CM2 = (PX * 10) ** 2
if __name__ == "__main__":
    photos, gab, gt = map(Path, sys.argv[1:4]); vert, bleu, _ = masques(gab)
    kl = int(10 * PX) | 1; u8 = cv2.erode((vert | bleu).astype(np.uint8) * 255, np.ones((kl, kl), np.uint8)); u = u8 > 0
    k = int(FEN_MM * PX) | 1; kd = int(30 * PX) | 1
    for n in ("0093", "0136", "0190", "0228"):
        im = charger(photos / f"DSC_{n}_Calée.JPG"); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        gp = cv2.imread(str(gt / f"gt_pitting_{n}.png"), 0) > 0; gc = cv2.imread(str(gt / f"gt_cuivre_{n}.png"), 0) > 0
        p = analyser_zone(g, u8, PX); piq = ((p["_piq"] > 0) & u).astype(np.float32)
        part = 100 * cv2.boxFilter(piq, -1, (k, k)) / np.maximum(cv2.boxFilter(u.astype(np.float32), -1, (k, k)), 1e-6) * u
        pred = part >= ALERTE; gpd = cv2.dilate(gp.astype(np.uint8), np.ones((kd, kd), np.uint8)) > 0
        ins = 100 * piq[gp & u].mean() if (gp & u).any() else 0; out = 100 * piq[~gpd & u].mean()
        prec = 100 * (pred & gpd).sum() / max(pred.sum(), 1); rec = 100 * (pred & gp).sum() / max(gp.sum(), 1)
        print(f"{n} PITTING  zone Paula {gp.sum()/CM2:.0f} cm² | part piquée dans sa zone {ins:.2f} % vs hors zone {out:.2f} % (x{ins/max(out,1e-6):.0f}) | alertes: précision {prec:.0f} %, rappel {rec:.0f} %")
        cu_pct, cu = mesurer(im, (vert | bleu).astype(np.uint8) * 255, PX); cu = cu > 0
        if gc.any():
            print(f"{n} CUIVRE   zone Paula {gc.sum()/CM2:.0f} cm² | mon cuivre {cu.sum()/CM2:.0f} cm² | recouvrement {100*(cu&gc).sum()/max(gc.sum(),1):.0f} % de sa zone, précision {100*(cu&gc).sum()/max(cu.sum(),1):.0f} %")
        else:
            print(f"{n} CUIVRE   Paula : aucun | mon cuivre {cu.sum()/CM2:.1f} cm² ({cu_pct:.2f} %)")

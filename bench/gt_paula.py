"""Masques de référence tirés des pages annotées de Paula (rendus q-N.png de son PDF) : jaune = pitting, vert = cuivre.
Calage : correspondance de gabarit entre la photo calée de Pierre et la page rendue (échelle = largeur page / 8354 px).
Sortie : masques au format du canevas v3 (8354x8268) réduit de 2 -> 4177x4134, dans outputs/paula_gt/.
Usage : python -m bench.gt_paula <photos> <rendus_paula> <sortie>"""
import sys
from pathlib import Path
import cv2, numpy as np

PAGES = {"0093": 1, "0136": 2, "0190": 3, "0228": 4}
DEC_V3 = 741          # lignes ajoutées en haut dans le canevas v3 (0136 est resté sur l'ancien canevas)

def gris(im): return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

def masque(rendu, nom):
    hsv = cv2.cvtColor(rendu, cv2.COLOR_BGR2HSV); h, s, v = [hsv[:, :, i] for i in range(3)]
    if nom == "jaune": m = (h >= 22) & (h <= 38) & ((s > 150) & (v > 70) | (s > 120) & (v > 150))
    else: m = (h >= 55) & (h <= 85) & (s > 100) & (v > 90)
    return cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0

if __name__ == "__main__":
    photos, rendus, sortie = map(Path, sys.argv[1:4]); sortie.mkdir(parents=True, exist_ok=True)
    for n, p in PAGES.items():
        q = cv2.imread(str(rendus / f"q-{p}.png")); s = q.shape[1] / 8354.0
        img = cv2.imread(str(photos / f"DSC_{n}_Calée.JPG"), cv2.IMREAD_REDUCED_COLOR_8)  # 1/8
        ancien = img.shape[0] * 8 < 8000
        dec = 0 if ancien else DEC_V3
        x0, x1, y0, y1 = 1300, 7000, 2400 - DEC_V3 + dec, 7400 - DEC_V3 + dec   # coeur de la tôle, en coordonnées de CETTE image
        tpl = gris(cv2.resize(img[y0 // 8:y1 // 8, x0 // 8:x1 // 8], None, fx=8 * s, fy=8 * s, interpolation=cv2.INTER_AREA))
        res = cv2.matchTemplate(gris(q), tpl, cv2.TM_CCOEFF_NORMED); _, mx, _, loc = cv2.minMaxLoc(res)
        # position de l'origine de l'image (en px de rendu) -> coordonnées plein format de l'ancien canevas
        ox = loc[0] - x0 * s; oy = loc[1] - y0 * s
        print(n, "page", p, "corrélation", round(float(mx), 3), "origine image dans la page", round(float(ox), 1), round(float(oy), 1))
        H, W = 8268 // 2, 8354 // 2
        for nom, cle in (("jaune", "pitting"), ("vert", "cuivre")):
            m = masque(q, nom); out = np.zeros((H, W), np.uint8)
            ys, xs = np.where(m)
            X = ((xs - ox) / s / 2).astype(int); Y = ((ys - oy) / s / 2 + (DEC_V3 // 2 if ancien else 0)).astype(int)
            ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H); out[Y[ok], X[ok]] = 255
            out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))   # comble les pixels clairsemés du rendu
            cv2.imwrite(str(sortie / f"gt_{cle}_{n}.png"), out); print("  ", cle, "surface", round(float((out > 0).sum()) / (2.95 * 10) ** 2), "cm²")

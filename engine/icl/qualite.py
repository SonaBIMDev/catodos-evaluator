"""Contrôle de qualité du calage et de la prise de vue, avant l'analyse.
Compare le contour de la tôle à la zone verte du gabarit (médiane sur toute la hauteur / largeur : un défaut local
comme un coin abîmé ne la déplace pas) et vérifie netteté et exposition.
États : ok / a_controler / sin_resultado. Seuils provisoires, réglés sur les cinq cathodes calées."""
import cv2, numpy as np
from engine.icl.bord import _fond_exterieur

SEUIL_DECALAGE_MM = (6.0, 20.0)     # |décalage médian| : à contrôler / sin resultado
SEUIL_INCLINAISON_MM_M = (8.0, 25.0)  # dérive du bord le long de la hauteur
SEUIL_NETTETE = (25.0, 6.0)        # variance du laplacien (plus bas = plus flou)
SEUIL_SATURATION_PCT = (3.0, 10.0)
FENETRE_MM = 80.0

def _bords(plaque, zone, px):
    ys, xs = np.where(zone); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    fen = int(FENETRE_MM * px); rows = np.arange(y0 + int(0.1 * (y1 - y0)), y1 - int(0.1 * (y1 - y0)), 4)
    L, R = [], []
    for r in rows:
        a = plaque[r, max(x0 - fen, 0):x0 + fen]; b = plaque[r, x1 - fen:x1 + fen]
        L.append(max(x0 - fen, 0) + int(np.argmax(a)) if a.any() else np.nan)
        R.append(x1 - fen + (len(b) - 1 - int(np.argmax(b[::-1]))) if b.any() else np.nan)
    L, R = np.array(L, float), np.array(R, float)
    cols = np.arange(x0 + int(0.2 * (x1 - x0)), x1 - int(0.2 * (x1 - x0)), 8); B = []
    for c in cols:
        a = plaque[max(y1 - fen, 0):y1 + fen, c]
        B.append(max(y1 - fen, 0) + (len(a) - 1 - int(np.argmax(a[::-1]))) if a.any() else np.nan)
    B = np.array(B, float)
    return rows, L, R, B, (x0, x1, y1)

def controler(bgr, zone_verte, px_par_mm):
    plaque = ~_fond_exterieur(bgr); rows, L, R, B, (x0, x1, y1) = _bords(plaque, zone_verte, px_par_mm)
    dl = (np.nanmedian(L) - x0) / px_par_mm; dr = (x1 - np.nanmedian(R)) / px_par_mm; db = (y1 - np.nanmedian(B)) / px_par_mm
    pente = lambda v: 1000 * np.polyfit(rows[~np.isnan(v)], v[~np.isnan(v)], 1)[0]
    incl = max(abs(pente(L)), abs(pente(R)))   # px/px -> mm/m (même échelle)
    zone_img = zone_verte & plaque; g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    nettete = float(cv2.Laplacian(g, cv2.CV_64F)[zone_img].var()); sat = 100 * float((g[zone_img] >= 250).mean() + (g[zone_img] <= 8).mean())
    raisons = []; etat = "ok"
    def noter(niv, texte):
        nonlocal etat; raisons.append(texte)
        etat = "sin_resultado" if niv == 2 or etat == "sin_resultado" else "a_controler"
    for nom, d in (("gauche", dl), ("droit", dr), ("bas", db)):
        a = abs(d)
        if a >= SEUIL_DECALAGE_MM[1]: noter(2, f"bord {nom} décalé de {d:+.0f} mm par rapport au gabarit")
        elif a >= SEUIL_DECALAGE_MM[0]: noter(1, f"bord {nom} décalé de {d:+.0f} mm par rapport au gabarit")
    if incl >= SEUIL_INCLINAISON_MM_M[1]: noter(2, f"bords inclinés ({incl:.0f} mm/m)")
    elif incl >= SEUIL_INCLINAISON_MM_M[0]: noter(1, f"bords inclinés ({incl:.0f} mm/m)")
    if nettete < SEUIL_NETTETE[1]: noter(2, f"image floue (netteté {nettete:.0f})")
    elif nettete < SEUIL_NETTETE[0]: noter(1, f"image peu nette (netteté {nettete:.0f})")
    if sat >= SEUIL_SATURATION_PCT[1]: noter(2, f"exposition : {sat:.0f} % de pixels saturés")
    elif sat >= SEUIL_SATURATION_PCT[0]: noter(1, f"exposition : {sat:.0f} % de pixels saturés")
    return dict(etat=etat, raisons=raisons, decalage_gauche_mm=round(float(dl), 1), decalage_droit_mm=round(float(dr), 1),
                decalage_bas_mm=round(float(db), 1), inclinaison_mm_m=round(float(incl), 1), nettete=round(nettete), saturation_pct=round(sat, 2))

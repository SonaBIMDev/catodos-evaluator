"""Manque de matière sur les bords de la tôle (gauche, droit, bas), mesuré vers l'intérieur.

On compare le contour réel de la tôle (fond blanc du canevas exclu) au bord théorique donné
par la zone verte du gabarit. Provisoire : le bord théorique suppose que votre calage place le bord
de la tôle sur le bord de la zone verte.
"""
import cv2
import numpy as np

SEUIL_BLANC = 250        # un pixel dont les trois canaux dépassent ce seuil est du fond
SEUIL_MM = 5.0           # défaut retenu à partir de 5 mm (proposition technique)
MARGE_ANGLE_MM = 5.0     # angles ignorés (les coins de la cathode neuve sont d'équerre)
TOLERANCE_AJUSTEMENT_MM = 1.5   # écart accepté pour qu'un point compte dans l'ajustement du bord


def _fond_exterieur(bgr):
    """Masque du fond blanc relié au pourtour du canevas."""
    blanc = (bgr.min(axis=2) >= SEUIL_BLANC).astype(np.uint8)
    blanc = cv2.morphologyEx(blanc, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(blanc, connectivity=4)
    bord = np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))
    bord = bord[bord > 0]
    fond = np.isin(lab, bord)
    # les lignes fines du gabarit restées dans l'image (1 à 2 px) ne sont pas de la tôle : on les retire
    tole = cv2.morphologyEx((~fond).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    return tole == 0


def _segments(profondeur_mm, px_par_mm, seuil):
    """Tronçons contigus où la profondeur dépasse le seuil : (début, fin, longueur mm, profondeur max mm)."""
    ok = np.nan_to_num(profondeur_mm, nan=0) >= seuil
    res, i, n = [], 0, len(ok)
    while i < n:
        if ok[i]:
            j = i
            while j + 1 < n and ok[j + 1]:
                j += 1
            res.append((i, j, round((j - i + 1) / px_par_mm, 1), round(float(profondeur_mm[i:j + 1].max()), 1)))
            i = j + 1
        else:
            i += 1
    return res


def mesurer_bords(bgr, masque_plaque, px_par_mm, seuil_mm=SEUIL_MM):
    """Retourne, par bord, la profondeur du manque (mm) le long du bord et les tronçons ≥ seuil."""
    fond = _fond_exterieur(bgr)
    plaque = masque_plaque > 0
    ys, xs = np.where(plaque)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    marge = int(10 * px_par_mm)  # on ignore les angles
    res = {}
    # bord gauche et droit : pour chaque ligne, distance entre le bord théorique et le premier pixel de tôle
    prof_g, prof_d = [], []
    for y in range(y0 + marge, y1 - marge):
        ligne = ~fond[y, x0 - int(30 * px_par_mm): x1 + int(30 * px_par_mm)]
        dec = x0 - int(30 * px_par_mm)
        idx = np.where(ligne)[0]
        if len(idx) == 0:
            prof_g.append(np.nan); prof_d.append(np.nan); continue
        prof_g.append((idx.min() + dec - x0) / px_par_mm)
        prof_d.append((x1 - (idx.max() + dec)) / px_par_mm)
    prof_b = []
    for x in range(x0 + marge, x1 - marge):
        col = ~fond[y0: y1 + int(30 * px_par_mm), x]
        idx = np.where(col)[0]
        prof_b.append(np.nan if len(idx) == 0 else (y1 - (idx.max() + y0)) / px_par_mm)
    for nom, p, decal in (("gauche", prof_g, y0 + marge), ("droit", prof_d, y0 + marge), ("bas", prof_b, x0 + marge)):
        p = np.array(p, dtype=float)
        res[nom] = {"profondeur_mm": p, "decalage_px": decal,
                    "troncons": _segments(p, px_par_mm, seuil_mm),
                    "max_mm": round(float(np.nanmax(p)), 1) if np.isfinite(p).any() else None}
    res["_fond"] = fond
    return res


def ajuster_bord(profondeur_mm, degre, tol_mm=TOLERANCE_AJUSTEMENT_MM, iterations=6):
    """Ajuste la ligne réelle du bord (droite ou courbe douce) et retourne l'écart vers l'intérieur.

    Un manque de matière éloigne le bord de sa ligne : on ajuste donc sur les points les plus extérieurs,
    en écartant peu à peu ceux qui s'en éloignent de plus de tol_mm. Un simple décalage de calage disparaît.
    """
    x = np.arange(len(profondeur_mm), dtype=float)
    y = np.asarray(profondeur_mm, dtype=float)
    ok = np.isfinite(y)
    if ok.sum() < 20:
        return np.full(len(y), np.nan)
    garde = ok.copy()
    garde &= y <= np.nanpercentile(y[ok], 60)  # départ : on prend la moitié la plus extérieure
    coef = np.polyfit(x[garde], y[garde], degre)
    for _ in range(iterations):
        res = y - np.polyval(coef, x)
        garde = ok & (res <= tol_mm) & (res >= -tol_mm)
        if garde.sum() < 20:
            break
        coef = np.polyfit(x[garde], y[garde], degre)
    return y - np.polyval(coef, x)


def mesurer_bords_ajuste(bgr, masque_plaque, px_par_mm, seuil_mm=SEUIL_MM):
    """Comme mesurer_bords, mais l'écart est pris par rapport à la ligne ajustée sur le bord réel."""
    brut = mesurer_bords(bgr, masque_plaque, px_par_mm, seuil_mm)
    coupe = int(MARGE_ANGLE_MM * px_par_mm)
    res = {"_fond": brut["_fond"]}
    for nom, degre in (("gauche", 1), ("droit", 1), ("bas", 2)):
        b = brut[nom]
        p = b["profondeur_mm"][coupe: len(b["profondeur_mm"]) - coupe]
        ecart = ajuster_bord(p, degre)
        res[nom] = {"profondeur_mm": ecart, "decalage_px": b["decalage_px"] + coupe,
                    "troncons": _segments(ecart, px_par_mm, seuil_mm),
                    "max_mm": round(float(np.nanmax(ecart)), 1) if np.isfinite(ecart).any() else None,
                    "brut_max_mm": b["max_mm"]}
    return res

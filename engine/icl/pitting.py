"""Estimation visuelle du pitting d'un coupon ou d'une zone de tôle (ASTM G46, colonnes A et B).

Mesure la densité et la taille des piqûres visibles. La profondeur (colonne C) n'est pas évaluable sur photo.
Les seuils sont des réglages provisoires, à calibrer sur la planche G2/G3/G4 d'ICL.
"""
import cv2
import numpy as np

# Réglages provisoires (à calibrer)
SIGMA_FOND_MM = 6.0      # échelle du fond local retiré pour isoler les taches sombres
CONTRASTE_MIN = 18       # écart de gris minimal par rapport au fond local
AIRE_MIN_MM2 = 3.0       # plus petite piqûre comptée (provisoire)
MARGE_MM = 6.0           # marge ignorée sur les bords du coupon
ZONE_ETIQUETTE = (0.30, 0.70, 0.03, 0.50)  # (x0, x1, y0, y1) en fraction du coupon : lettres « G3 » à ignorer


def analyser(gris, px_par_mm):
    """Retourne les mesures de pitting d'une image redressée en niveaux de gris."""
    h, w = gris.shape
    sigma = max(1.5, SIGMA_FOND_MM * px_par_mm)
    fond = cv2.GaussianBlur(gris.astype(np.float32), (0, 0), sigma)
    ecart = fond - gris.astype(np.float32)
    masque = (ecart > CONTRASTE_MIN).astype(np.uint8)
    utile = np.zeros_like(masque)
    m = int(MARGE_MM * px_par_mm)
    utile[m:h - m, m:w - m] = 1
    x0, x1, y0, y1 = ZONE_ETIQUETTE
    utile[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    masque &= utile
    n, _, stats, cent = cv2.connectedComponentsWithStats(masque, connectivity=8)
    aires_mm2 = stats[1:, cv2.CC_STAT_AREA] / (px_par_mm ** 2)
    garde = aires_mm2 >= AIRE_MIN_MM2
    aires = aires_mm2[garde]
    surface_utile_cm2 = utile.sum() / (px_par_mm ** 2) / 100.0
    return {
        "piqures": int(garde.sum()),
        "densite_par_cm2": round(float(garde.sum()) / surface_utile_cm2, 3),
        "aire_moyenne_mm2": round(float(aires.mean()), 2) if len(aires) else 0.0,
        "part_sombre_pct": round(float(masque.sum()) / utile.sum() * 100, 2),
        "_masque": masque, "_utile": utile, "_centres": cent[1:][garde], "_aires": aires,
    }


# Une tache plus grande que cette aire n'est pas une piqûre (cercle de séchage, tache, ombre)
AIRE_MAX_PIQURE_MM2 = 40.0
MARGE_ZONE_MM = 15.0     # marge ignorée sur le pourtour de la zone (bords, cubrebordes, lignes du gabarit)


def analyser_zone(gris, masque_zone, px_par_mm):
    """Pitting sur une zone quelconque (masque 0/255) d'une photo calée.

    Le fond local est calculé uniquement dans la zone (convolution normalisée),
    pour que le blanc hors tôle ne fausse pas les bords.
    Les taches plus grandes que AIRE_MAX_PIQURE_MM2 sont comptées à part (« grandes taches »).
    """
    zone = (masque_zone > 0).astype(np.float32)
    m = int(MARGE_ZONE_MM * px_par_mm)
    if m > 0:
        zone = cv2.erode(zone, np.ones((2 * m + 1, 2 * m + 1), np.uint8))
    g = gris.astype(np.float32)
    sigma = max(1.5, SIGMA_FOND_MM * px_par_mm)
    num = cv2.GaussianBlur(g * zone, (0, 0), sigma)
    den = cv2.GaussianBlur(zone, (0, 0), sigma) + 1e-6
    ecart = num / den - g
    sombre = ((ecart > CONTRASTE_MIN) & (zone > 0)).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(sombre, connectivity=8)
    aires = stats[1:, cv2.CC_STAT_AREA] / (px_par_mm ** 2)
    gros = np.zeros(n, bool)
    gros[1:] = aires > AIRE_MAX_PIQURE_MM2
    candidates = (aires >= AIRE_MIN_MM2) & (aires <= AIRE_MAX_PIQURE_MM2)
    piq_masque = _formes_piqures(sombre, px_par_mm)
    nb_candidates = int(candidates.sum())
    ids_ok = np.unique(lab[piq_masque]); ids_ok = ids_ok[ids_ok > 0]
    piq = np.zeros(n, bool); piq[ids_ok] = True
    surface_cm2 = zone.sum() / (px_par_mm ** 2) / 100.0
    return {
        "piqures": int(piq.sum()),
        "candidates_avant_filtre": nb_candidates,
        "densite_par_cm2": round(float(piq.sum()) / surface_cm2, 3),
        "part_piqures_pct": round(float((piq[lab]).sum()) / zone.sum() * 100, 2),
        "grandes_taches": int(gros.sum()),
        "part_grandes_taches_pct": round(float((gros[lab]).sum()) / zone.sum() * 100, 2),
        "_piq": piq[lab], "_gros": gros[lab],
    }


# Filtre de forme : une piqûre est une tache compacte et pleine
ALLONGEMENT_MAX = 3.0     # rapport longueur/largeur maximal (au-delà : rayure)
REMPLISSAGE_MAX = 1.6     # aire avec trou rempli / aire (au-delà : anneau)
SOLIDITE_MIN = 0.55       # aire / aire de l'enveloppe convexe


def _formes_piqures(sombre, px_par_mm):
    """Retourne le masque des taches compactes et pleines (piqûres plausibles) et celui des rejetées."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sombre, connectivity=8)
    contours, hier = cv2.findContours(sombre, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    garde = np.zeros(n, bool)
    aire_min = AIRE_MIN_MM2 * px_par_mm ** 2
    aire_max = AIRE_MAX_PIQURE_MM2 * px_par_mm ** 2
    for c in contours:
        pass
    # on travaille composante par composante dans sa boîte englobante
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < aire_min or a > aire_max:
            continue
        sub = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        rempli = cv2.contourArea(c)
        hull = cv2.contourArea(cv2.convexHull(c))
        if hull <= 0 or rempli <= 0:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        long_, court = max(rw, rh), max(min(rw, rh), 1e-3)
        if (long_ / court <= ALLONGEMENT_MAX and rempli / a <= REMPLISSAGE_MAX
                and a / hull >= SOLIDITE_MIN):
            garde[i] = True
    return garde[lab]

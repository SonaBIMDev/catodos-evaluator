"""Estimation visuelle du pitting d'un coupon ou d'une zone de tôle (ASTM G46, colonnes A et B).

Mesure la densité et la taille des piqûres visibles. La profondeur (colonne C) n'est pas évaluable sur photo.
Les seuils sont des réglages provisoires, à calibrer sur la planche G2/G3/G4 d'ICL.
"""
import cv2
import numpy as np

# Réglages provisoires (à calibrer)
SIGMA_FOND_MM = 6.0      # échelle du fond local retiré pour isoler les taches sombres
CONTRASTE_MIN = 18       # écart de gris minimal par rapport au fond local
AIRE_MIN_MM2 = 1.0       # plus petite piqûre comptée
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

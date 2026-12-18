"""Détection du cuivre collé par la teinte (provisoire, à calibrer avec ICL)."""
import cv2
import numpy as np

# Réglages provisoires (cuivre métallique orange à rouge-brun)
H_MIN, H_MAX = 3, 22          # teinte OpenCV (0-180)
S_MIN = 70                    # saturation minimale (0-255)
V_MIN = 45                    # luminosité minimale (évite le bruit des zones noires)
AIRE_MIN_MM2 = 4.0            # ignore les points isolés


def mesurer(bgr, masque, px_par_mm):
    """Retourne (pourcentage du masque couvert par du cuivre, masque du cuivre)."""
    # équilibre des blancs « gray world » pour limiter l'effet de l'éclairage
    f = bgr.astype(np.float32)
    zone = masque > 0
    moy = np.array([f[:, :, c][zone].mean() for c in range(3)])
    f = np.clip(f * (moy.mean() / moy), 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.2), cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    cu = ((h >= H_MIN) & (h <= H_MAX) & (s >= S_MIN) & (v >= V_MIN) & zone).astype(np.uint8)
    cu = cv2.morphologyEx(cu, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cu, connectivity=8)
    aire_min = AIRE_MIN_MM2 * px_par_mm ** 2
    garde = np.zeros(n, bool)
    garde[1:] = stats[1:, cv2.CC_STAT_AREA] >= aire_min
    cu = garde[lab].astype(np.uint8) * 255
    return 100.0 * (cu > 0).sum() / max(zone.sum(), 1), cu

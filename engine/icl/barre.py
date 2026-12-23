"""Perte de matière de la barre, mesurée sur les extrémités nues (hors tôle).
Principe : épaisseur verticale de la barre colonne par colonne ; la barre est cintrée mais son épaisseur reste constante.
Perte = épaisseur nominale (percentile 85 du tronçon) - épaisseur locale, après filtre médian (anti-pixels isolés).
La pointe (derniers 25 mm, sensible au recadrage) est rapportée séparément et n'entre pas dans la décision."""
import cv2, numpy as np

SEUIL_MM = 5.0
POINTE_MM = 25.0
FILTRE_MM = 5.0

def profil(im, y_plaque):
    nb = cv2.morphologyEx((im[:y_plaque + 20].min(axis=2) < 235).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nb = cv2.morphologyEx(nb, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0  # comble les traits clairs fins (reflets, lignes du gabarit)
    top = np.full(im.shape[1], np.nan); bot = top.copy()
    for x in range(im.shape[1]):
        ys = np.where(nb[:y_plaque, x])[0]
        if len(ys):
            r = np.split(ys, np.where(np.diff(ys) > 1)[0] + 1)[0]; top[x], bot[x] = r[0], r[-1]
    return top, bot

def mesurer_extremites(im, x_gauche, x_droite, y_plaque, px_par_mm):
    """x_gauche / x_droite : colonnes où commence / finit la zone de soudure (là où la tôle prend le relais)."""
    top, bot = profil(im, y_plaque); ep = (bot - top) / px_par_mm; res = {}
    k = int(FILTRE_MM * px_par_mm) | 1
    for nom, a, b in (("gauche", 0, x_gauche - 20), ("droite", x_droite + 20, im.shape[1])):
        idx = np.where(~np.isnan(ep[a:b]))[0] + a
        if len(idx) < 50: res[nom] = None; continue
        seg = ep[idx[0]:idx[-1] + 1].copy(); seg = np.where(np.isnan(seg), np.nanmedian(seg), seg)
        seg = cv2.medianBlur(seg.astype(np.float32).reshape(1, -1), 5).ravel() if k < 5 else np.convolve(np.pad(seg, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
        nominal = float(np.percentile(seg, 85)); manque = nominal - seg
        t = int(POINTE_MM * px_par_mm); coeur = manque[t:-t] if len(manque) > 2 * t else manque
        pointe = np.r_[manque[:t], manque[-t:]]
        res[nom] = dict(epaisseur_nominale_mm=round(nominal, 1), perte_max_mm=round(float(coeur.max()), 1),
                        longueur_ge_seuil_mm=round(float((coeur >= SEUIL_MM).sum() / px_par_mm)), pointe_max_mm=round(float(pointe.max()), 1))
    return res

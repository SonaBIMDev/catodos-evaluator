"""Analyse complète des photos calées (gabarit v3 : 8354x8268).
Zones du gabarit : vert = corps (manque de matière, cuivre, pitting) ; bleu = partie haute (cuivre, pitting) ;
orange = zone d'étude de la soudure ; rouge = barre.
Usage : python -m bench.run_tout <photos> <gabarit> <sortie>"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from engine.icl.bord import _fond_exterieur
from engine.icl.cuivre import mesurer
from engine.icl.pitting import analyser_zone
from engine.icl.barre import mesurer_extremites
from engine.icl.qualite import controler

R = 2; PX = 5.9 / R; LISERE_MM = 10; W, H = 8354, 8268; Y_PLAQUE = 940 // R

def masques(gab):
    t = cv2.imread(str(gab)); b, g, r = [t[:, :, i].astype(int) for i in range(3)]
    k = np.ones((5, 5), np.uint8)
    f = lambda c: cv2.resize(cv2.morphologyEx(c.astype(np.uint8) * 255, cv2.MORPH_OPEN, k), (W // R, H // R), interpolation=cv2.INTER_NEAREST) > 0
    return (f((g > 150) & (r < 120) & (b < 120)), f((b > 150) & (r < 120) & (b - g > 40)),
            f((r > 200) & (g > 100) & (g < 200) & (b < 90)))

def charger(f):
    im = cv2.imread(str(f), cv2.IMREAD_REDUCED_COLOR_2)
    if im.shape[0] < H // R:  # ancien canevas : on recale en haut
        pad = np.full((H // R - im.shape[0], im.shape[1], 3), 255, np.uint8); im = np.vstack([pad, im])
    return im

def soudure(im, orange):
    """Écart (mm) entre le bas de la barre et le haut de la tôle, uniquement sur les colonnes de la zone orange."""
    nb = cv2.morphologyEx((im[:Y_PLAQUE + 200].min(axis=2) < 235).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    cols = orange.any(axis=0); gap = np.full(im.shape[1], np.nan)
    for x in np.where(cols)[0]:
        ys = np.where(nb[:Y_PLAQUE, x])[0]
        if len(ys): gap[x] = (Y_PLAQUE - np.split(ys, np.where(np.diff(ys) > 1)[0] + 1)[0][-1]) / PX
    blanc = (im.min(axis=2) >= 245) & orange  # fond visible dans la zone orange
    return gap, blanc

if __name__ == "__main__":
    photos, gab, sortie = map(Path, sys.argv[1:4]); sortie.mkdir(parents=True, exist_ok=True)
    vert, bleu, orange = masques(gab); union = (vert | bleu).astype(np.uint8) * 255
    kl = int(LISERE_MM * PX) | 1; pit_zone = cv2.erode(union, np.ones((kl, kl), np.uint8))
    out = {}
    for f in sorted(photos.glob("DSC_*_Cal*e.JPG")):
        n = f.stem[4:8]; im = charger(f); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        manque = (_fond_exterieur(im) & vert).astype(np.uint8)
        k = max(3, int(5 * PX) | 1); ep = cv2.morphologyEx(manque, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        nn, lab, st, _ = cv2.connectedComponentsWithStats(ep, connectivity=8)
        zones = [[int(st[i][2] / PX), int(st[i][3] / PX)] for i in range(1, nn) if st[i][4] / PX ** 2 >= 25]
        qc = controler(im, vert, PX)
        cu, _ = mesurer(im, union, PX); p = analyser_zone(g, pit_zone, PX)
        gap, blanc = soudure(im, orange); ok = np.where(gap >= 5)[0]
        xo = np.where(orange.any(axis=0))[0]; barre = mesurer_extremites(im, xo.min(), xo.max(), Y_PLAQUE, PX)
        out[n] = dict(calage=qc, manque_zones_mm=zones, manque_total_mm2=round(float(ep.sum()) / PX ** 2),
            cuivre_pct=round(float(cu), 2), pitting_piqures=int(p['piqures']), pitting_densite_cm2=round(float(p['densite_par_cm2']), 3),
            pitting_part_pct=round(float(p['part_piqures_pct']), 2),
            soudure_ecart_max_mm=round(float(np.nanmax(gap)), 1), soudure_longueur_ge5_mm=round(len(ok) / PX) if len(ok) else 0,
            soudure_x_mm=[round(float(ok.min()) / PX), round(float(ok.max()) / PX)] if len(ok) else None,
            barre_perte_max_mm=max(v['perte_max_mm'] for v in barre.values() if v), barre_detail=barre,
            soudure_fond_visible_mm2=round(float(blanc.sum()) / PX ** 2))
        print(n, out[n], flush=True)
    json.dump(out, open(sortie / "resultats.json", "w"), indent=1)

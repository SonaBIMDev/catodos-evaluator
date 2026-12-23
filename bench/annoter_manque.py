"""Sortie POC « manque de matière » : image annotée + JSON.
Usage : python -m bench.annoter_manque <photo_calee> <masques> <sortie> [statuts]
Un statut par zone, séparés par des virgules (mesure, a_verifier), dans l'ordre des zones (de gauche à droite, puis de haut en bas)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from engine.icl.bord import _fond_exterieur

REDUC = 4
PX_MM = 5.9 / REDUC
SEUIL_MM = 5.0
POLICE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def zones_manque(img, masque):
    manque = (_fond_exterieur(img) & masque).astype(np.uint8)
    k = max(3, int(SEUIL_MM * PX_MM) | 1)
    epais = cv2.morphologyEx(manque, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(epais, connectivity=8)
    dt = cv2.distanceTransform(epais, cv2.DIST_L2, 5)
    zs = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        zs.append({"bbox_px": [int(x), int(y), int(w), int(h)], "aire_mm2": round(a / PX_MM ** 2),
                   "epaisseur_max_mm": round(float(dt[lab == i].max()) * 2 / PX_MM, 1)})
    zs.sort(key=lambda z: (z["bbox_px"][0], z["bbox_px"][1]))
    return zs, manque


if __name__ == "__main__":
    photo, masques, sortie = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    statuts = sys.argv[4].split(",") if len(sys.argv) > 4 else []
    sortie.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(photo), cv2.IMREAD_REDUCED_COLOR_4)
    m = cv2.resize(cv2.imread(str(masques / "masque_plaque.png"), 0), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    ys, xs = np.where(m); x0, y0 = xs.min(), ys.min()
    zs, manque = zones_manque(img, m)
    ov = img.copy(); ov[manque > 0] = (0, 255, 0)
    ov = cv2.addWeighted(img, 0.5, ov, 0.5, 0)
    pil = Image.fromarray(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil)
    f = ImageFont.truetype(POLICE, 26)
    res = []
    for i, z in enumerate(zs):
        x, y, w, h = z["bbox_px"]; st = statuts[i] if i < len(statuts) else "a_verifier"
        col = (255, 0, 0) if st == "mesure" else (255, 160, 0)
        z.update({"id": i + 1, "variable": "manque_matiere_corps", "statut": st,
                  "position_mm": {"x": round((x - x0) / PX_MM), "y": round((y - y0) / PX_MM)},
                  "largeur_mm": round(w / PX_MM), "hauteur_mm": round(h / PX_MM)})
        res.append(z)
        d.rectangle([x - 6, y - 6, x + w + 6, y + h + 6], outline=col, width=4)
        txt = f"{i + 1}. Manque de matière : {z['largeur_mm']} × {z['hauteur_mm']} mm, épaisseur max {z['epaisseur_max_mm']} mm" + (" (à vérifier)" if st != "mesure" else "")
        tx = max(10, min(x + w - 620, pil.width - 640)); ty = y - 40 if y > 60 else y + h + 12
        d.rectangle([tx - 4, ty - 2, tx + 640, ty + 32], fill=(255, 255, 255)); d.text((tx, ty), txt, fill=col, font=f)
    pil.save(sortie / f"{photo.stem}_manque_annotee.jpg", quality=90)
    out = {"photo": photo.name, "echelle_px_par_mm_pleine_resolution": 5.9, "seuil_mm": SEUIL_MM,
           "origine": "coin haut-gauche de la zone de dépôt du gabarit", "zones": res}
    (sortie / f"{photo.stem}_manque.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))

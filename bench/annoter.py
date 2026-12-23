"""Sortie POC des deux critères évalués : manque de matière (corps) et cuivre collé.
Usage : python -m bench.annoter <photos> <masques> <sortie> [statuts_manque_par_photo.json]
Écrit, par photo, <photo>_annotee.jpg et <photo>.json."""
import json, os, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from engine.icl.cuivre import mesurer as mesurer_cuivre
from bench.annoter_manque import zones_manque, POLICE

REDUC = 4
PX_MM = 5.9 / REDUC
# bande entre le bas de la gaine et le haut de la zone verte (hors zone de dépôt) : lignes 1024 à 1603 en pleine résolution
DEC = int(os.environ.get("DECALAGE_Y_PX", "0"))
BANDE_HAUTE = (1024 + DEC, 1603 + DEC)
FILTRE = os.environ.get("FILTRE_PHOTOS", "").split(",") if os.environ.get("FILTRE_PHOTOS") else None


def regions_cuivre(cu, x0, y0, n_max=5):
    n, lab, st, _ = cv2.connectedComponentsWithStats((cu > 0).astype(np.uint8), connectivity=8)
    idx = sorted(range(1, n), key=lambda i: -st[i, cv2.CC_STAT_AREA])[:n_max]
    out = []
    for i in idx:
        x, y, w, h, a = st[i]
        out.append({"bbox_px": [int(x), int(y), int(w), int(h)], "aire_mm2": round(a / PX_MM ** 2),
                    "position_mm": {"x": round((x - x0) / PX_MM), "y": round((y - y0) / PX_MM)},
                    "largeur_mm": round(w / PX_MM), "hauteur_mm": round(h / PX_MM)})
    return out


if __name__ == "__main__":
    photos, masques, sortie = map(Path, sys.argv[1:4])
    statuts = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8")) if len(sys.argv) > 4 else {}
    sortie.mkdir(parents=True, exist_ok=True)
    m0 = cv2.imread(str(masques / "masque_plaque.png"), 0)
    f = ImageFont.truetype(POLICE, 26); fp = ImageFont.truetype(POLICE, 32)
    for fich in sorted(photos.glob("DSC_*_Cal*e.JPG")):
        if FILTRE and not any(t in fich.stem for t in FILTRE):
            continue
        img = cv2.imread(str(fich), cv2.IMREAD_REDUCED_COLOR_4)
        m = cv2.resize(m0, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.where(m > 0); x0, y0 = xs.min(), ys.min()
        # critère : manque de matière
        zs, manque = zones_manque(img, m > 0)
        st_photo = statuts.get(fich.stem, [])
        # critère : cuivre collé
        pct, cu = mesurer_cuivre(img, m, PX_MM)
        regs = regions_cuivre(cu, x0, y0)
        band = np.zeros_like(m); a, b = int(BANDE_HAUTE[0] / REDUC), int(BANDE_HAUTE[1] / REDUC)
        band[a:b, x0:xs.max() + 1] = 255
        pct_b, cu_b = mesurer_cuivre(img, band, PX_MM)
        ov = img.copy(); ov[manque > 0] = (0, 255, 0); ov = cv2.addWeighted(img, 0.55, ov, 0.45, 0)
        cnt, _ = cv2.findContours((cu > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnt, -1, (255, 0, 255), 3)
        cnt_b, _ = cv2.findContours((cu_b > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnt_b, -1, (0, 165, 255), 3)
        pil = Image.fromarray(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil)
        res_manque = []
        for i, z in enumerate(zs):
            x, y, w, h = z["bbox_px"]; stt = st_photo[i] if i < len(st_photo) else "a_verifier"
            col = (255, 0, 0) if stt == "mesure" else (255, 160, 0)
            z.update({"id": i + 1, "variable": "manque_matiere_corps", "statut": stt,
                      "position_mm": {"x": round((x - x0) / PX_MM), "y": round((y - y0) / PX_MM)},
                      "largeur_mm": round(w / PX_MM), "hauteur_mm": round(h / PX_MM)})
            res_manque.append(z)
            d.rectangle([x - 6, y - 6, x + w + 6, y + h + 6], outline=col, width=4)
            txt = f"M{i + 1}. Manque de matière {z['largeur_mm']}×{z['hauteur_mm']} mm" + ("" if stt == "mesure" else " (à vérifier)")
            tx = max(10, min(x + w - 520, pil.width - 540)); ty = y - 40 if y > 60 else y + h + 12
            d.rectangle([tx - 4, ty - 2, tx + 540, ty + 32], fill=(255, 255, 255)); d.text((tx, ty), txt, fill=col, font=f)
        bandeau = f"Cuivre collé : {pct:.2f} % de la zone de dépôt (provisoire)"
        d.rectangle([20, pil.height - 70, 20 + 900, pil.height - 20], fill=(255, 255, 255))
        d.text((30, pil.height - 66), bandeau, fill=(200, 0, 200), font=fp)
        if pct_b > 0:
            d.text((30, 20), f"Cuivre hors zone de dépôt (bande haute, non compté) : {pct_b:.1f} %", fill=(255, 140, 0), font=fp)
        pil.save(sortie / f"{fich.stem}_annotee.jpg", quality=90)
        out = {"photo": fich.name, "echelle_px_par_mm_pleine_resolution": 5.9,
               "origine": "coin haut-gauche de la zone de dépôt du gabarit",
               "manque_matiere_corps": {"seuil_mm": 5.0, "zones": res_manque},
               "cuivre_colle": {"pourcentage_zone_depot": round(pct, 2), "statut": "provisoire",
                                "principales_regions": regs,
                                "bande_haute_hors_zone_pct": round(pct_b, 2)}}
        (sortie / f"{fich.stem}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(fich.stem, "manque:", [(z["largeur_mm"], z["hauteur_mm"], z["statut"]) for z in res_manque], "cuivre %", round(pct, 2), "bande haute %", round(pct_b, 2))

"""Banc d'essai pitting : redresse chaque coupon, mesure à plusieurs échelles, écrit un CSV et des images annotées.

Usage : python -m bench.run_pitting <dossier_photos> <coupons.json> <dossier_sortie>
"""
import csv, json, sys
from pathlib import Path
import cv2
from engine.core.geometry import redresser
from engine.icl import pitting

ECHELLES = (4.0, 2.0, 1.0)  # px par mm ; 1.0 = résolution d'une photo de cathode entière


def main(dossier, fichier_coupons, sortie):
    dossier, sortie = Path(dossier), Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(fichier_coupons).read_text(encoding="utf-8"))
    lignes = []
    for nom, coupons in cfg.items():
        if nom.startswith("_") or not isinstance(coupons, dict):
            continue
        image = cv2.imread(str(dossier / nom))
        for grade, coins in coupons.items():
            for ppm in ECHELLES:
                rect = redresser(image, coins, cfg["largeur_mm"], cfg["hauteur_mm"], ppm)
                gris = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
                r = pitting.analyser(gris, ppm)
                lignes.append({"photo": nom, "coupon": grade, "px_par_mm": ppm,
                               **{k: v for k, v in r.items() if not k.startswith("_")}})
                ann = rect.copy()
                ann[r["_masque"] > 0] = (0, 0, 255)
                cv2.imwrite(str(sortie / f"{Path(nom).stem}_{grade}_{int(ppm)}ppm.jpg"), ann)
    champs = ["photo", "coupon", "px_par_mm", "piqures", "densite_par_cm2", "aire_moyenne_mm2", "part_sombre_pct"]
    with open(sortie / "pitting.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=champs, delimiter=";")
        w.writeheader(); w.writerows(lignes)
    for l in lignes:
        print(l["photo"], l["coupon"], l["px_par_mm"], l["piqures"], l["densite_par_cm2"], l["aire_moyenne_mm2"], l["part_sombre_pct"])


if __name__ == "__main__":
    main(*sys.argv[1:4])

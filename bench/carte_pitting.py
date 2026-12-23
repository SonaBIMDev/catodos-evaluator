"""Carte de densité de pitting par fenêtre glissante (100x100 mm) sur zones verte+bleue.
Usage : python -m bench.carte_pitting <photos> <gabarit> <sortie>"""
import sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from engine.icl.pitting import analyser_zone
from bench.run_tout import masques, charger, PX

FEN_MM = 100; LISERE_MM = 10; PLEIN = 1.0; AFFICHE = 0.12; ALERTE = 0.25  # % de surface piquée

if __name__ == "__main__":
    photos, gab, sortie = map(Path, sys.argv[1:4]); sortie.mkdir(parents=True, exist_ok=True)
    vert, bleu, _ = masques(gab); u0 = (vert | bleu).astype(np.uint8) * 255
    kl = int(LISERE_MM * PX) | 1; u8 = cv2.erode(u0, np.ones((kl, kl), np.uint8)); u = u8 > 0
    k = int(FEN_MM * PX) | 1; ys, xs = np.where(u); y0, y1, x0, x1 = ys.min() - 20, ys.max() + 20, xs.min() - 20, xs.max() + 20
    for f in sorted(photos.glob("DSC_*_Cal*e.JPG")):
        n = f.stem[4:8]; im = charger(f); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        p = analyser_zone(g, u8, PX); piq = ((p["_piq"] > 0) & u).astype(np.float32)
        num = cv2.boxFilter(piq, -1, (k, k)); den = cv2.boxFilter(u.astype(np.float32), -1, (k, k))
        part = np.where(den > 0.5, 100 * num / np.maximum(den, 1e-6), 0) * u
        col = cv2.applyColorMap(np.clip(part / PLEIN * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        base = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); base = (base * 0.6 + 255 * 0.4).astype(np.uint8)
        m = (part >= AFFICHE)[..., None]
        out = np.where(m, cv2.addWeighted(base, 0.35, col, 0.65, 0), base)
        cnt, _ = cv2.findContours((part >= ALERTE).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnt, -1, (0, 0, 0), 3)
        cm2 = float((part >= ALERTE).sum()) / (PX * 10) ** 2
        print(n, f"fenêtre max {part.max():.2f} %  surface >= {ALERTE} % : {cm2:.0f} cm²  (zone étudiée {u.sum()/(PX*10)**2:.0f} cm²)")
        carte = out[y0:y1, x0:x1]; Wc = carte.shape[1]; Hh = 230
        pil = Image.new("RGB", (Wc, Hh + carte.shape[0]), "white"); pil.paste(Image.fromarray(cv2.cvtColor(carte, cv2.COLOR_BGR2RGB)), (0, Hh))
        d = ImageDraw.Draw(pil); F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34); Fp = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        d.text((20, 10), f"DSC_{n} - densité de piqûres (fenêtre {FEN_MM}x{FEN_MM} mm, zones verte + bleue)", font=F, fill=(0, 0, 0))
        bx0, bx1, by = 20, min(Wc - 40, 1500), 80
        for i in range(bx1 - bx0):
            c = cv2.applyColorMap(np.array([[int(255 * i / (bx1 - bx0))]], np.uint8), cv2.COLORMAP_JET)[0, 0]; d.line([bx0 + i, by, bx0 + i, by + 40], fill=(int(c[2]), int(c[1]), int(c[0])))
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            x = bx0 + int((bx1 - bx0) * v / PLEIN); d.line([x, by + 40, x, by + 52], fill=(0, 0, 0), width=3); d.text((x - 40, by + 56), f"{v:g} %" + ("+" if v == PLEIN else ""), font=Fp, fill=(0, 0, 0))
        d.text((20, by + 100), f"gris : < {AFFICHE} %   |   contour noir : > {ALERTE} % (seuil d'alerte provisoire)   |   % = surface classée piqûre dans la fenêtre", font=Fp, fill=(60, 60, 60))
        pil.save(sortie / f"DSC_{n}_Calée_pitting_carte.jpg", quality=90)

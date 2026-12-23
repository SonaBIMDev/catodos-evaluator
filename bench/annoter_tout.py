"""Images annotées de l'analyse complète avec légende de couleurs. Usage : python -m bench.annoter_tout <photos> <gabarit> <sortie>"""
import sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from engine.icl.bord import _fond_exterieur
from engine.icl.cuivre import mesurer
from engine.icl.pitting import analyser_zone
from bench.run_tout import masques, charger, soudure, R, PX, Y_PLAQUE
from bench.run_barre import profil
from engine.icl.barre import mesurer_extremites
from engine.icl.qualite import controler

SEUIL_CUIVRE_PCT = 0.3  # en dessous : traces, pas de cuivre signalé

POL = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
PAULA = {"0093": "corps oui · cuivre non · pitting G2 · soudure non", "0136": "corps non · cuivre non · pitting G2 · soudure non",
         "0190": "corps oui · cuivre non · pitting G2 · soudure non", "0228": "corps oui · cuivre oui (haut) · pitting G1 · soudure non",
         "0170": "corps oui · pitting G1 · soudure OUI (pas une cathode ICL)"}
BGR = dict(manque=(0, 0, 255), cuivre=(255, 0, 255), piq=(0, 255, 255), soud=(0, 140, 255), vert=(0, 200, 0), bleu=(255, 120, 0))
LEG = [("manque", "Manque de matière"), ("cuivre", "Cuivre collé"), ("piq", "Piqûres"), ("soud", "Soudure (zone d'étude / défaut)"),
       ("vert", "Zone corps (vert)"), ("bleu", "Zone haute (bleu)")]

if __name__ == "__main__":
    photos, gab, sortie = map(Path, sys.argv[1:4]); sortie.mkdir(parents=True, exist_ok=True)
    vert, bleu, orange = masques(gab); union = (vert | bleu).astype(np.uint8) * 255
    for f in sorted(photos.glob("DSC_*_Cal*e.JPG")):
        n = f.stem[4:8]; im = charger(f); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        manque = (_fond_exterieur(im) & vert).astype(np.uint8)
        k = max(3, int(5 * PX) | 1); ep = cv2.morphologyEx(manque, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        cu_pct, cuv = mesurer(im, union, PX); kl = int(10 * PX) | 1; p = analyser_zone(g, cv2.erode(union, np.ones((kl, kl), np.uint8)), PX); piq = p["_piq"] > 0
        ov = im.copy(); ov[ep > 0] = BGR["manque"]; cuivre_ok = cu_pct >= SEUIL_CUIVRE_PCT
        if cuivre_ok: ov[cuv > 0] = BGR["cuivre"]; ov[piq] = BGR["piq"]
        out = cv2.addWeighted(im, 0.45, ov, 0.55, 0)
        for m, c in ((vert, BGR["vert"]), (bleu, BGR["bleu"]), (orange, BGR["soud"])):
            cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(out, cnt, -1, c, 4)
        gap, blanc = soudure(im, orange); sel = np.where(gap >= 5)[0]; segs = []
        if len(sel):
            top, _ = profil(im, 0, im.shape[1])
            for seg in np.split(sel, np.where(np.diff(sel) > 3)[0] + 1):
                if len(seg) < 5 * PX: continue
                segs.append(seg)
                pts = [(int(x), int(Y_PLAQUE - gap[x] * PX)) for x in seg] + [(int(seg[-1]), Y_PLAQUE), (int(seg[0]), Y_PLAQUE)]
                lay = out.copy(); cv2.fillPoly(lay, [np.array(pts)], BGR["soud"]); out = cv2.addWeighted(lay, 0.8, out, 0.2, 0)
        zones = []
        nn, lab, st, _ = cv2.connectedComponentsWithStats(ep, connectivity=8)
        for i in range(1, nn):
            x, y, w, h, a = st[i]
            if a / PX ** 2 >= 25: zones.append(f"{int(w/PX)}x{int(h/PX)}"); cv2.rectangle(out, (x - 6, y - 6), (x + w + 6, y + h + 6), BGR["manque"], 4)
        marge = 520; out = np.vstack([np.full((marge, out.shape[1], 3), 255, np.uint8), out])
        pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil); F = ImageFont.truetype(POL, 46)
        pc = float(np.nanmax(gap)); M = marge
        qc = controler(im, vert, PX)
        xo = np.where(orange.any(axis=0))[0]; bar = mesurer_extremites(im, xo.min(), xo.max(), Y_PLAQUE, PX); bmax = max(v['perte_max_mm'] for v in bar.values() if v)
        for seg in segs:
            ymax = int(top[seg].min()) if not np.all(np.isnan(top[seg])) else Y_PLAQUE - 150
            yb = M + int(np.nanmin(top[seg])) - 50; xa, xb = int(seg[0]), int(seg[-1])
            d.line([xa, yb, xb, yb], fill=(255, 140, 0), width=10); d.line([xa, yb - 25, xa, yb + 25], fill=(255, 140, 0), width=10); d.line([xb, yb - 25, xb, yb + 25], fill=(255, 140, 0), width=10)
            L = (xb - xa) / PX; im_max = int(seg[np.nanargmax(gap[seg])]); gm = float(np.nanmax(gap[seg]))
            d.text((xa - 600, yb - 70), f"Soudure absente (≥ 5 mm) : {L:.0f} mm", font=F, fill=(255, 110, 0))
            ytop = M + int(Y_PLAQUE - gm * PX); yplate = M + Y_PLAQUE
            d.line([im_max + 45, ytop, im_max + 45, yplate], fill=(255, 140, 0), width=10); d.line([im_max + 20, ytop, im_max + 70, ytop], fill=(255, 140, 0), width=8); d.line([im_max + 20, yplate, im_max + 70, yplate], fill=(255, 140, 0), width=8)
            d.text((im_max + 90, (ytop + yplate) // 2 - 25), f"écart max {gm:.1f} mm", font=F, fill=(255, 110, 0))
            zoom = (max(xa - 700, 0), M + int(np.nanmin(top[seg])) - 200, min(xb + 900, pil.width), yplate + 260)
            segs_zoom = pil.crop(zoom); segs_zoom = segs_zoom.resize((segs_zoom.width * 2, segs_zoom.height * 2)); segs_zoom.save(sortie / f"DSC_{n}_Calée_soudure_zoom.jpg", quality=90)
        lignes = [f"DSC_{n} - analyse SonaBIM (POC, provisoire)",
                  f"Corps : manque ≥ 5 mm = {', '.join(zones) + ' mm' if zones else 'aucun'}",
                  (f"Cuivre (zones verte + bleue) : {cu_pct:.2f} %" if cuivre_ok else f"Cuivre : non détecté (traces {cu_pct:.2f} %, seuil {SEUIL_CUIVRE_PCT} %)"),
                  f"Pitting (zones verte + bleue) : {p['densite_par_cm2']:.3f} /cm², {p['piqures']} piqûres",
                  f"Soudure : défaut, voir cotes sur l'image" if segs else f"Soudure : écart max {pc:.1f} mm, aucune zone ≥ 5 mm",
                  (f"Calage : OK (écarts de bord ≤ {max(abs(qc['decalage_gauche_mm']), abs(qc['decalage_droit_mm']), abs(qc['decalage_bas_mm'])):.0f} mm)" if qc["etat"] == "ok" else f"Calage : {qc['etat'].replace('_', ' ').upper()} - " + " ; ".join(qc["raisons"])),
                  f"Barre : perte max {bmax:.1f} mm (seuil 5 mm, extrémités)",
                  f"Paula : {PAULA[n]}"]
        for i, t in enumerate(lignes): d.text((30, 14 + 62 * i), t, font=F, fill=(0, 0, 0) if i else (180, 0, 0))
        for i, (c, t) in enumerate(LEG):
            x = 2300 + (i // 3) * 900; y = 24 + 62 * (i % 3) * 1.0 + 20
            b, g_, r = BGR[c]; d.rectangle([x, y, x + 60, y + 40], fill=(r, g_, b)); d.text((x + 80, y - 4), t, font=F, fill=(0, 0, 0))
        pil.save(sortie / f"DSC_{n}_Calée_analyse.jpg", quality=88); print(n, "ok", flush=True)

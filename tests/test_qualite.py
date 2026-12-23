import numpy as np
from engine.icl.qualite import controler

PX = 1.0
def cathode(decalage=0, taille=(600, 500)):
    img = np.full((taille[0], taille[1], 3), 255, np.uint8)
    rng = np.random.default_rng(0); texte = rng.integers(90, 160, (400, 300, 3), dtype=np.uint8)
    img[100:500, 100 + decalage:400 + decalage] = texte
    zone = np.zeros(taille, bool); zone[100:500, 100:400] = True
    return img, zone

def test_calage_ok():
    img, zone = cathode(); assert controler(img, zone, PX)["etat"] == "ok"

def test_decalage_detecte():
    img, zone = cathode(decalage=12); r = controler(img, zone, PX)
    assert r["etat"] == "a_controler" and abs(r["decalage_gauche_mm"]) > 6

def test_grand_decalage_sin_resultado():
    img, zone = cathode(decalage=30); assert controler(img, zone, PX)["etat"] == "sin_resultado"

# catodos-evaluator : règles du projet

## Le projet en bref
- SonaBIM (une SAS, jamais « studio de développement ») réalise pour E3 (client d'ICL) un évaluateur de cathodes RT : à partir de photos, il détecte les défauts d'une cathode permanente ISA/KIDD.
- Étapes : POC de 4 semaines, puis solution complète (moteur, API, interface, base d'inspections).

## Périmètre du POC
- Perte de matière sur les bords de la tôle, à partir de 5 mm (position, surface en mm²).
- Pitting : grade G1 à G3 acceptable, G4 et G5 non acceptables. Estimation visuelle selon la densité et la taille des piqûres (ASTM G46, colonnes A et B). La profondeur n'est pas évaluée ; le rapport doit le dire.
- Cuivre adhérent en % de la surface (seuil de 10 % proposé, à valider avec ICL).
- Ruptures de soudure : soudure manquante ou fissure de 2 à 5 cm. La hauteur du cordon n'est pas mesurée.
- QR : lisible, présent mais illisible (saisie à la main), ou absent (nouvelle cathode).
- Hors POC : prise de vue, automates, temps de cycle, verticalité, torsion, épaisseur de la tôle.

## Géométrie
- Tôle : 1 018 mm de large, 1 238 mm de haut au total (environ 1 140 mm visibles sous la gaine, à confirmer). Surface de dépôt : 1 000 × 1 000 mm.
- Les bandes de plastique blanches sur les côtés (cubrebordes) font partie de la cathode et masquent le bord de la tôle. Elles peuvent être absentes sur certaines photos.
- Redressement par 4 points, sortie à 1 px = 1 mm.
- Tolérance annoncée : ±3 mm, sans garantie à ce stade. Un défaut proche du seuil (4,5 mm de réparation, 5 mm de rejet) ne peut pas être tranché : le résultat a trois états (conforme, à vérifier, au-dessus du seuil).

## Règles de code
- Tout en français : réponses, commentaires, documentation, messages de commit.
- Python 3.10 ou plus. Moteur : OpenCV et NumPy. API : FastAPI. Interface : TypeScript et Vite.
- Licences : uniquement permissives (Apache, BSD, MIT). Jamais de GPL ni d'AGPL (par exemple YOLO d'Ultralytics), car le code source sera cédé à E3.
- Séparer les briques génériques (`engine/core` : redressement, mesures, QR) de ce qui est propre à ICL (`engine/icl` : seuils, réglages, grades). Les seuils sont dans un fichier de configuration, pas dans le code.
- Toute sortie du moteur est un JSON stable (cathode, défauts avec position et surface en mm, grade, état, incertitude).
- Tests Vitest/pytest à côté du code.

## Données
- Les photos d'ICL, la proposition commerciale et les documents sources ne vont jamais sur GitHub (voir `.gitignore`).
- Photos pour le banc d'essai : `IMAGES_SELECTIONNEES/` (dont `Pitting/` pour la planche G2/G3/G4).

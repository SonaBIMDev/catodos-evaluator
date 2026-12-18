# catodos-evaluator : règles du projet

## Le projet en bref
- SonaBIM (une SAS, jamais « studio de développement ») réalise pour E3 (client d'ICL) un évaluateur de cathodes RT : à partir de photos, il détecte les défauts d'une cathode permanente ISA/KIDD.
- Étapes : POC de 4 semaines, puis solution complète (moteur, API, interface, base d'inspections).

## Périmètre du POC (proposition technique signée : « Propuesta técnica - Evaluador SonaBIM a E3 20261123 v4 »)
- Cinq variables, défauts à partir de 5 mm, chacune justifiée par une image annotée (position, taille en mm, variable concernée) :
  1. Manque de matière sur la barre : à partir de 5 mm, mesuré depuis la ligne de bord vers l'intérieur, en vertical et en horizontal.
  2. Manque de matière sur le corps (tôle) : même règle.
  3. Soudure : discontinuité du cordon, en mm, à partir de 5 mm, mesurée depuis les extrémités vers le centre.
  4. Pitting : grade, en distinguant G3 de G4 (estimation visuelle selon la densité et la taille, la profondeur n'est pas évaluée).
  5. Cuivre collé : % de la surface (10 % non admissible dans la solution complète).
- En cas de doute, le moteur répond « sin resultado » plutôt que de se tromper.
- Le POC ne fait que diagnostiquer : pas de décision tolérable ou non, ni de destination de la cathode.
- Exclu du POC : défauts de moins de 5 mm, lecture du QR ou du code, traçabilité, verticalité, flambage, état des oreilles, API, visuel utilisateur, installation sur le serveur d'ICL.
- Entraînement sur les photos déjà prises par E3 chez ICL ; SonaBIM corrige la perspective de chaque photo par rapport au gabarit (DWG). Essais en semaine 4 à Calama : au moins 20 cathodes, photos de face (F) et de dos (D), mesure manuelle de référence par E3 sans connaître le diagnostic, comparaison puis ajustement du moteur.
- Photos de la semaine 4 : appareil 61 Mpx (Sony α7R IV ou équivalent) sur trépied, objectif fixe de 50 mm, 2 panneaux LED en lumière croisée, fond gris mat.
- Les critères de chaque variable partent des photos de référence (ex. la planche de pitting G3) et sont calibrés avec ICL pendant les essais, par consensus.

## Géométrie
- Tôle : 1 018 mm de large, 1 238 mm de haut au total (environ 1 140 mm visibles sous la gaine, à confirmer). Surface de dépôt : 1 000 × 1 000 mm.
- Les bandes de plastique blanches sur les côtés (cubrebordes) font partie de la cathode et masquent le bord de la tôle. Elles peuvent être absentes sur certaines photos.
- Pour le POC, les photos sont calées à la main sur le gabarit (Photoshop ou AutoCAD) avant analyse : le recalage automatique n'est pas dans le périmètre. Un outil de redressement à 4 clics reste une option si le temps le permet.
- Échelle de travail : environ 3 px par mm (les originaux de 24 Mpx donnent environ 2,7 px par mm sur une tôle entière).
- Tolérance annoncée : ±3 mm, sans garantie à ce stade. Le tableau d'ICL donne 4,5 mm (réparation mineure) et 5 mm (rejet) pour les bords : la différence est sous la tolérance, donc le moteur rend la mesure avec son incertitude et laisse la décision à ICL.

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

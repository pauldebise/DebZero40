# Rapport — palier `medium`, 6-7 décembre 2026

## Résultat en une ligne

`m_res12_64` (0,99 M paramètres, 57,6 Mop, 1,78 ms) gagne **+1,2 point de top-1 au criblage**
et **+0,9 point sur ses propres shards de validation**, mais **perd 0,35 point sur le jeu
externe** (48,59 % contre 48,94 % pour `small`) et ne fait que **50,5 % au duel à temps égal**
(+3 Elo, IC95 −40/+47). **Pas d'adoption, `small` reste en production.**

## Chronologie

1. **Mesure (VPS, gratuit)** — six candidats construits avec la recette du 02/12 (blocs res
   3×3, contexte milieu, valeur 8 canaux). La profondeur bat la largeur sur ce CPU :
   `m_res12_64` 57,6 Mop en 1,78 ms contre `m_res10_72` 60,8 Mop en 2,24 ms. Trois finalistes
   retenus, `m_res10_72` et `m_res10_80` éliminés sans run.
2. **Criblage** (10 M positions, 4 époques, RTX 2000 Ada, 3 h 50) — `m_res12_64` 44,64 / 44,51
   (moyenne 44,57), `m_res8_80` 44,12 / 44,56 (44,34), `m_res9_80` 44,50 (une graine),
   témoin `small_res8_64` 43,33. Le témoin reproduit les 43,69 du 02/12 à 0,36 point près :
   le protocole est reproductible.
3. **Run complet** (20 M × 20 époques, 6 h 16, 1 128 s/époque) — top-1 validation **48,46 %**,
   WDL **88,52 %**. Le top-1 culmine à l'époque 19, la perte de validation à l'époque 20 :
   `best.pt` est donc l'époque 20, et la courbe monte encore quand le run s'arrête.
4. **Duel au temps égal** (200 parties, 1 s/coup, ouvertures appariées, VPS) — 82 victoires,
   38 nulles, 80 défaites : **50,5 % [44,2–56,8]**, +3 Elo [−40 ; +47]. Nœuds par coup :
   213 pour `small`, 163 pour le candidat, soit **1,31× moins** — exactement le déficit prédit
   par la mesure de latence (429 contre 566 nps).

## Le chiffre qui compte

| palier | params | top-1 externe | nœuds | duel |
| :--- | ---: | ---: | ---: | :--- |
| nano → small | 0,11 → 0,69 M (×6,1) | 43,75 → 48,94 (+5,2 pt) | 1,72× moins | **+115 Elo** |
| small → medium | 0,69 → 0,99 M (×1,43) | 48,94 → **48,59 (−0,35 pt)** | 1,31× moins | **+3 Elo** |

Le rendement ne s'effondre pas : il devient négatif. Sur les données qui n'ont servi ni à
l'entraînement ni à la sélection, le réseau plus gros est **derrière** le petit. Le +0,9 point
observé en validation était donc un artefact de ces shards précis (l'écart vaut ~6σ sur
250 000 positions, il est réel *sur eux* — et absent ailleurs).

Deux lectures, la seconde plus probable : soit 20 époques sur 20 M suffisent à surmémoriser
5 shards de validation devenus trop familiers à force de servir d'arbitre à chaque époque,
soit la capacité supplémentaire n'a simplement rien à apprendre de plus dans cette distribution
LC0 distillée. Dans les deux cas, la conclusion opérationnelle est la même : **à cette échelle,
sur un CPU qui fait tourner le MCTS en Python, la capacité supplémentaire ne se paie pas.**

L'écart de 0,35 point entre les deux mesures externes n'est pas significatif en soi (100 000
positions pour `small`, 250 000 pour `medium`, soit ±0,3 point à 95 % chacun) : ce qui est
significatif, c'est que **le gain de 0,9 point ne se reproduit pas**. Le duel, lui, ne laisse
aucun doute : 200 parties, +3 Elo dans un intervalle de ±44.

## Ce que ça dit de la gamme

Le palier `medium` est un cul-de-sac **pour le VPS** : le réseau n'apprend pas mieux sur des
données neuves, et même s'il l'avait fait, la contrainte n'est plus la qualité du réseau mais
le temps par coup. Deux suites possibles, à trancher plus tard :

- **réduire l'overhead du MCTS** (0,55 ms par nœud) : c'est le premier levier pour la force du
  moteur, mais **pas pour le palier medium**. À 1 s/coup, `small` obtient 575 nœuds et `medium`
  429 (ratio 0,75) ; si l'overhead tombait à 0, le ratio passerait à 0,67 — la réduction profite
  donc *relativement* au réseau le plus rapide. Autrement dit, gagner des nœuds rend l'écart de
  latence plus décisif, pas moins ;
- garder `medium` comme **référence de qualité** là où le temps n'est pas la contrainte
  (analyse hors ligne, inférence par lots sur GPU, où la latence par position s'aplatit).

## Budget

| poste | coût |
| :--- | ---: |
| Pod RTX 2000 Ada, 10 h 06 (criblage + run + exports) | 2,17 $ |
| Pod d'évaluation, 35 min (externe + calibration) | 0,14 $ |
| Disque et volume | 0,09 $ |
| Duel et mesures | 0 $ (VPS) |
| **Total** | **2,40 $** |

Le débit mesuré sur le pod avant de lancer (15 223 pos/s sur `m_res12_64`) a servi à fixer les
époques : l'estimation de 14 700 était à 4 % près.

## Évaluation externe

Tar 20240405, 250 000 positions jamais vues à l'entraînement ni à la validation :

| checkpoint | top-1 | WDL | inférence CPU |
| :--- | ---: | ---: | ---: |
| `best.pt` (époque 20) | 48,59 % | 88,15 % | 1,71 ms |
| `last.pt` | 48,59 % | 88,15 % | 1,72 ms |

`best` et `last` sont identiques : la perte de validation s'améliorait encore à la dernière
époque, donc le meilleur checkpoint *est* le dernier. La courbe n'était pas plate, elle
montait encore — mais elle montait sur des shards de validation déjà utilisés vingt fois.

Référence : `small_res8_64` avait mesuré 48,94 % de top-1 et 87,77 % de WDL sur 100 000
positions du même tar. Le réseau plus gros fait donc **0,35 point de moins** sur des données
neuves, avec un WDL légèrement meilleur (88,15 % contre 87,77 %).

## Calibration WDL

Sur les 250 000 positions de validation, avec l'ONNX réellement exporté :

| mesure | valeur |
| :--- | ---: |
| exactitude WDL | 88,52 % |
| ECE (erreur de calibration) | 0,3 % par classe |
| taux de nulles prédit / observé | 58,1 % / 58,0 % |
| Brier | 0,0502 |
| positions pires que le hasard (entropie > ln 3) | 4,6 % |

Le réseau est **très bien calibré** : il annonce 58 % de nulles là où il y en a 58 %, et son
erreur de calibration est de trois dixièmes de point. Ce n'est donc pas la qualité de
l'évaluation qui pèche dans ce palier — c'est le temps qu'elle coûte.

## Figures

- `docs/mesures/rapport_medium_2026-12-07/1_run_final.png` — les six courbes du run
  (perte, politique, WDL, top-1, exactitude, learning rate).
- `docs/mesures/rapport_medium_2026-12-07/2_criblage.png` — le criblage, graine par graine.
- `docs/mesures/rapport_medium_2026-12-07/figures.py` — les régénère depuis l'archive.

## Fichiers

- `~/runpod-archive/debzero-medium-20261207-0958/` — `best.pt`, `last.pt`, `history.jsonl`,
  `train.log`, les six historiques de criblage, `SCREEN_SUMMARY.txt`.
- `nets/v3/medium_m_res12_64.onnx` (4,0 Mo), exporté et utilisé par le duel et la calibration.
- `docs/mesures/duel_medium_vs_small.json` — 200 parties, nœuds, issues.
- `docs/PLAN_MEDIUM.md` — le plan et les mesures de latence qui l'ont précédé.
